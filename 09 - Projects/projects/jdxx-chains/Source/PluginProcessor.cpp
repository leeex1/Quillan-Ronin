/*
    JDXX Chains — audio processor implementation (v1.0.0).
    AGPL-3.0. See LICENSE.
*/
#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "PluginInfo.h"
#include <cmath>

// ---------------------------------------------------------------------------
JdxxChainsAudioProcessor::JdxxChainsAudioProcessor()
    : AudioProcessor (BusesProperties()
          .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
          .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "JDXCHAINS1", createParameterLayout())
{
    cacheParameterPtrs();
    outGain.setCurrentAndTargetValue (1.0f);
    bypassMix.setCurrentAndTargetValue (0.0f);
}

juce::AudioProcessorValueTreeState::ParameterLayout JdxxChainsAudioProcessor::createParameterLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    layout.add (std::make_unique<juce::AudioParameterChoice> (
        "mode", "Chain (JDXX role)",
        juce::StringArray { "Vocal — recording JDXX", "Vocal adlib", "Intro (hypeVox basis)",
                            "Pan (slowPan basis)", "Mastering JDXX" },
        0));

    layout.add (std::make_unique<juce::AudioParameterFloat> (
        "out_gain", "Output gain",
        juce::NormalisableRange<float> (-12.0f, 12.0f, 0.1f), 0.0f, " dB"));

    layout.add (std::make_unique<juce::AudioParameterBool> (
        "bypass", "Bypass", false));

    for (int i = 0; i < kMaxStages; ++i)
    {
        layout.add (std::make_unique<juce::AudioParameterBool> (
            stageParamId (i), "Stage " + juce::String (i + 1) + " Enabled", true));
    }

    return layout;
}

void JdxxChainsAudioProcessor::cacheParameterPtrs()
{
    modePtr    = apvts.getRawParameterValue ("mode");
    outGainPtr = apvts.getRawParameterValue ("out_gain");
    bypassPtr  = apvts.getRawParameterValue ("bypass");
    for (int i = 0; i < kMaxStages; ++i)
        stagePtrs[(size_t) i] = apvts.getRawParameterValue (stageParamId (i));
}

const juce::String JdxxChainsAudioProcessor::getName() const { return JDXX_CHAINS_NAME; }
bool JdxxChainsAudioProcessor::acceptsMidi() const { return false; }
bool JdxxChainsAudioProcessor::producesMidi() const { return false; }
double JdxxChainsAudioProcessor::getTailLengthSeconds() const { return 0.0; }

bool JdxxChainsAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    // Stereo only — the chains are mastered for stereo buses.
    return layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo()
        && layouts.getMainInputChannelSet()  == juce::AudioChannelSet::stereo();
}

void JdxxChainsAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    sr = sampleRate > 0.0 ? sampleRate : 48000.0;
    outGain.reset (sr, 0.02);       // 20 ms ramps
    bypassMix.reset (sr, 0.02);

    outGain.setCurrentAndTargetValue (
        std::pow (10.0f, outGainPtr->load (std::memory_order_relaxed) / 20.0f));
    bypassMix.setCurrentAndTargetValue (
        bypassPtr->load (std::memory_order_relaxed) > 0.5f ? 1.0f : 0.0f);

    // Pre-build all 5 chains off the audio thread (zero alloc on mode switch).
    for (int m = 0; m < kNumModes; ++m)
        chains[(size_t) m].build ((JdxxChains::ChainMode) m, sr);

    activeMode = juce::jlimit (0, kNumModes - 1,
                               (int) modePtr->load (std::memory_order_relaxed));

    // Pre-allocate dry buffer for RT-safe bypass crossfade.
    dryBuffer.setSize (2, juce::jmax (1, samplesPerBlock), false, false, true);
    inputPeak.store (0.0f, std::memory_order_relaxed);
    outputPeak.store (0.0f, std::memory_order_relaxed);
    setLatencySamples (0);
}

void JdxxChainsAudioProcessor::releaseResources()
{
    for (auto& c : chains)
        c.reset();
    inputPeak.store (0.0f, std::memory_order_relaxed);
    outputPeak.store (0.0f, std::memory_order_relaxed);
}

void JdxxChainsAudioProcessor::decayMeters (float factor) noexcept
{
    const float inP  = inputPeak.load  (std::memory_order_relaxed) * factor;
    const float outP = outputPeak.load (std::memory_order_relaxed) * factor;
    inputPeak.store  (inP  < 1.0e-5f ? 0.0f : inP,  std::memory_order_relaxed);
    outputPeak.store (outP < 1.0e-5f ? 0.0f : outP, std::memory_order_relaxed);
}

void JdxxChainsAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int n = buffer.getNumSamples();
    if (n <= 0 || buffer.getNumChannels() < 2)
        return;

    const int requestedMode = juce::jlimit (0, kNumModes - 1,
                                            (int) modePtr->load (std::memory_order_relaxed));
    if (requestedMode != activeMode)
    {
        activeMode = requestedMode;
        chains[(size_t) activeMode].reset();
    }

    auto& chain = chains[(size_t) activeMode];
    const int numMods = chain.getNumModules();
    for (int i = 0; i < numMods && i < kMaxStages; ++i)
        chain.setModuleEnabled (i, stagePtrs[(size_t) i]->load (std::memory_order_relaxed) > 0.5f);

    const float outDb = outGainPtr->load (std::memory_order_relaxed);
    outGain.setTargetValue (std::pow (10.0f, outDb / 20.0f));

    const bool bypassed = bypassPtr->load (std::memory_order_relaxed) > 0.5f;
    bypassMix.setTargetValue (bypassed ? 1.0f : 0.0f);

    auto* L = buffer.getWritePointer (0);
    auto* R = buffer.getWritePointer (1);

    // Track input peak before processing (lock-free).
    float blockInPeak = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        const float al = std::fabs (L[i]);
        const float ar = std::fabs (R[i]);
        if (al > blockInPeak) blockInPeak = al;
        if (ar > blockInPeak) blockInPeak = ar;
    }

    // RT-safe dry snapshot using pre-allocated buffer (chunked if host sends > samplesPerBlock).
    const bool needDry = bypassMix.getCurrentValue() > 0.0001f
                      || bypassMix.getTargetValue()  > 0.0001f;
    const int cap = dryBuffer.getNumSamples();
    const bool canCrossfade = needDry && (n <= cap);
    if (canCrossfade)
    {
        dryBuffer.copyFrom (0, 0, L, n);
        dryBuffer.copyFrom (1, 0, R, n);
    }

    if (needDry && ! canCrossfade && bypassed)
    {
        // Defensive fallback if host exceeds declared block size while bypassed.
        outGain.skip (n);
        bypassMix.skip (n);
        if (blockInPeak > inputPeak.load (std::memory_order_relaxed))
            inputPeak.store (blockInPeak, std::memory_order_relaxed);
        if (blockInPeak > outputPeak.load (std::memory_order_relaxed))
            outputPeak.store (blockInPeak, std::memory_order_relaxed);
        return;
    }

    chain.processBlock (L, R, n);

    const float* dryL = canCrossfade ? dryBuffer.getReadPointer (0) : nullptr;
    const float* dryR = canCrossfade ? dryBuffer.getReadPointer (1) : nullptr;

    float blockOutPeak = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        const float g  = outGain.getNextValue();
        const float bm = bypassMix.getNextValue();
        float wetL = L[i] * g;
        float wetR = R[i] * g;
        if (canCrossfade)
        {
            wetL = (1.0f - bm) * wetL + bm * dryL[i];
            wetR = (1.0f - bm) * wetR + bm * dryR[i];
        }
        L[i] = juce::jlimit (-1.0f, 1.0f, wetL);
        R[i] = juce::jlimit (-1.0f, 1.0f, wetR);

        const float al = std::fabs (L[i]);
        const float ar = std::fabs (R[i]);
        if (al > blockOutPeak) blockOutPeak = al;
        if (ar > blockOutPeak) blockOutPeak = ar;
    }

    if (blockInPeak > inputPeak.load (std::memory_order_relaxed))
        inputPeak.store (blockInPeak, std::memory_order_relaxed);
    if (blockOutPeak > outputPeak.load (std::memory_order_relaxed))
        outputPeak.store (blockOutPeak, std::memory_order_relaxed);
}

juce::AudioProcessorEditor* JdxxChainsAudioProcessor::createEditor()
{
    return new JdxxChainsAudioProcessorEditor (*this);
}

void JdxxChainsAudioProcessor::getStateInformation (juce::MemoryBlock& dest)
{
    if (auto xml = apvts.copyState().createXml())
        copyXmlToBinary (*xml, dest);
}

void JdxxChainsAudioProcessor::setStateInformation (const void* data, int size)
{
    if (auto xml = getXmlFromBinary (data, size))
        if (xml->hasTagName (apvts.state.getType()))
            apvts.replaceState (juce::ValueTree::fromXml (*xml));
}

// JUCE entry point — creates the processor the host will talk to.
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new JdxxChainsAudioProcessor();
}
