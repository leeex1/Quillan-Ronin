/*
    JDXX Chains — audio processor shell (JUCE 8)

    Hosts the five JDXX chains as one plugin. Zero latency by design.
    Real-time safe: all 5 chain instances and dry bypass buffer are
    pre-allocated in prepareToPlay() — zero heap allocations in processBlock().
    Host automation (v1.0.0): chain mode, per-stage bypass (1..9), output gain,
    global bypass, plus lock-free input/output peak metering.

    AGPL-3.0. Derivative of RoninEQ. See LICENSE.
*/
#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>
#include "Chains/ChainEngine.h"
#include <array>
#include <atomic>

class JdxxChainsAudioProcessor : public juce::AudioProcessor
{
public:
    static constexpr int kMaxStages = 9;
    static constexpr int kNumModes  = (int) JdxxChains::ChainMode::NumModes;

    JdxxChainsAudioProcessor();
    ~JdxxChainsAudioProcessor() override = default;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override;
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return getName(); }
    void changeProgramName (int, const juce::String&) override {}

    bool acceptsMidi() const override;
    bool producesMidi() const override;
    double getTailLengthSeconds() const override;

    void getStateInformation (juce::MemoryBlock& dest) override;
    void setStateInformation (const void* data, int size) override;

    static juce::String stageParamId (int stageIndex)
    {
        return "stage" + juce::String (stageIndex + 1) + "_enabled";
    }

    // Lock-free peak meter reads (message thread consumes & decays).
    float getInputPeak()  const noexcept { return inputPeak.load  (std::memory_order_relaxed); }
    float getOutputPeak() const noexcept { return outputPeak.load (std::memory_order_relaxed); }
    void  decayMeters (float factor) noexcept;

    // APVTS: mode (5), stage1..9_enabled, output gain, bypass.
    juce::AudioProcessorValueTreeState apvts;

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    void cacheParameterPtrs();

    // All 5 chains pre-built in prepareToPlay() so mode switching is RT-safe.
    std::array<JdxxChains::ChainInstance, (size_t) kNumModes> chains;
    int activeMode = 0;

    // Cached raw parameter pointers (zero map lookup on the audio thread).
    std::atomic<float>* modePtr    = nullptr;
    std::atomic<float>* outGainPtr = nullptr;
    std::atomic<float>* bypassPtr  = nullptr;
    std::array<std::atomic<float>*, (size_t) kMaxStages> stagePtrs {};

    // Pre-allocated dry copy buffer for click-free bypass crossfade.
    juce::AudioBuffer<float> dryBuffer;

    double sr = 48000.0;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> outGain;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> bypassMix;  // 0 = wet, 1 = dry

    std::atomic<float> inputPeak  { 0.0f };
    std::atomic<float> outputPeak { 0.0f };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (JdxxChainsAudioProcessor)
};
