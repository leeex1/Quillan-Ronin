/*
    JDXX Chains — editor implementation (v1.0.0).
    AGPL-3.0. See LICENSE.
*/
#include "PluginEditor.h"
#include "PluginProcessor.h"
#include "PluginInfo.h"
#include "Chains/ChainSpecs.h"
#include <cmath>

namespace
{
float peakToDb (float peak) noexcept
{
    if (peak <= 1.0e-5f) return -96.0f;
    return juce::jlimit (-96.0f, 6.0f, 20.0f * std::log10 (peak));
}

float dbToNorm (float db) noexcept
{
    return juce::jlimit (0.0f, 1.0f, (db + 60.0f) / 66.0f); // -60 .. +6 dB
}
} // namespace

JdxxChainsAudioProcessorEditor::JdxxChainsAudioProcessorEditor (JdxxChainsAudioProcessor& p)
    : AudioProcessorEditor (&p), processor (p)
{
    setResizable (true, true);
    setSize (620, 480);

    titleLabel.setText (juce::String (JDXX_CHAINS_NAME) + "  v" + JDXX_CHAINS_VERSION_STRING,
                        juce::dontSendNotification);
    titleLabel.setFont (juce::Font (juce::FontOptions().withHeight (22.0f).withStyle ("Bold")));
    titleLabel.setColour (juce::Label::textColourId, juce::Colours::white);
    addAndMakeVisible (titleLabel);

    roleLabel.setColour (juce::Label::textColourId, juce::Colour (0xffffc44d));
    roleLabel.setFont (juce::Font (juce::FontOptions().withHeight (13.0f).withStyle ("Bold")));
    addAndMakeVisible (roleLabel);

    modeBox.addItemList ({ "Vocal — recording JDXX", "Vocal adlib", "Intro (hypeVox basis)",
                           "Pan (slowPan basis)", "Mastering JDXX" }, 1);
    addAndMakeVisible (modeBox);
    modeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>
        (processor.apvts, "mode", modeBox);

    gainSlider.setSliderStyle (juce::Slider::LinearHorizontal);
    gainSlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 64, 22);
    gainSlider.setRange (-12.0, 12.0);
    gainSlider.setTextValueSuffix (" dB");
    gainSlider.setName ("Output gain");
    addAndMakeVisible (gainSlider);
    gainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>
        (processor.apvts, "out_gain", gainSlider);

    bypassButton.setButtonText ("Global Bypass");
    bypassButton.setColour (juce::ToggleButton::tickColourId, juce::Colour (0xffff5c5c));
    addAndMakeVisible (bypassButton);
    bypassAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>
        (processor.apvts, "bypass", bypassButton);

    for (int i = 0; i < kMaxStages; ++i)
    {
        auto& btn = stageButtons[(size_t) i];
        btn.setColour (juce::ToggleButton::textColourId, juce::Colour (0xffd5dbe7));
        btn.setColour (juce::ToggleButton::tickColourId, juce::Colour (0xff59d98c));
        addAndMakeVisible (btn);
        stageAttachments[(size_t) i] =
            std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>
                (processor.apvts, JdxxChainsAudioProcessor::stageParamId (i), btn);
    }

    footerNote.setText (
        "JDXX chains — spec 2026-11-02 (live BandLab presets). Zero latency · RT-safe prebuilt chains · Click any stage to A/B.",
        juce::dontSendNotification);
    footerNote.setFont (juce::Font (juce::FontOptions().withHeight (11.5f)));
    footerNote.setColour (juce::Label::textColourId, juce::Colour (0xff8b93a7));
    addAndMakeVisible (footerNote);

    updateChainView();
    startTimerHz (20);
}

JdxxChainsAudioProcessorEditor::~JdxxChainsAudioProcessorEditor()
{
    stopTimer();
}

void JdxxChainsAudioProcessorEditor::timerCallback()
{
    const int mode = (int) processor.apvts.getRawParameterValue ("mode")->load();
    if (mode != lastShownMode)
        updateChainView();

    displayInPeak  = processor.getInputPeak();
    displayOutPeak = processor.getOutputPeak();
    processor.decayMeters (0.86f);
    repaint();
}

void JdxxChainsAudioProcessorEditor::updateChainView()
{
    const int mode = juce::jlimit (0, JdxxChainsAudioProcessor::kNumModes - 1,
                                   (int) processor.apvts.getRawParameterValue ("mode")->load());
    lastShownMode = mode;

    const auto& spec = JdxxChains::getChainSpec ((JdxxChains::ChainMode) mode);
    roleLabel.setText ("Role: " + juce::String (spec.jdxxRole)
                       + "  (" + juce::String (spec.numModules) + " stages, in load-bearing order)",
                       juce::dontSendNotification);

    for (int i = 0; i < kMaxStages; ++i)
    {
        auto& btn = stageButtons[(size_t) i];
        if (i < spec.numModules)
        {
            btn.setButtonText (juce::String (i + 1) + ".  " + spec.modules[i].name);
            btn.setVisible (true);
        }
        else
        {
            btn.setVisible (false);
        }
    }
    repaint();
}

void JdxxChainsAudioProcessorEditor::paint (juce::Graphics& g)
{
    g.fillAll (juce::Colour (0xff0b0d12));

    // Stage panel card
    const auto card = juce::Rectangle<int> (16, 128, getWidth() - 32, 260);
    g.setColour (juce::Colour (0xff14161c));
    g.fillRoundedRectangle (card.toFloat(), 6.0f);
    g.setColour (juce::Colour (0xff262b36));
    g.drawRoundedRectangle (card.toFloat(), 6.0f, 1.0f);

    // Live IN / OUT peak meters
    auto drawMeter = [&] (const char* label, float peak, int y)
    {
        const float db = peakToDb (peak);
        const float norm = dbToNorm (db);
        const bool clip = peak >= 0.999f;

        g.setColour (juce::Colour (0xff8b93a7));
        g.setFont (juce::Font (juce::FontOptions().withHeight (11.5f).withStyle ("Bold")));
        g.drawText (label, 16, y, 36, 16, juce::Justification::centredLeft);

        const int barX = 56;
        const int barW = getWidth() - 144;
        g.setColour (juce::Colour (0xff1b1f28));
        g.fillRoundedRectangle ((float) barX, (float) y + 3.0f, (float) barW, 10.0f, 3.0f);

        const juce::Colour fillCol = clip ? juce::Colour (0xffff4d4d)
                                          : (db > -6.0f ? juce::Colour (0xffffc44d)
                                                        : juce::Colour (0xff59d98c));
        if (norm > 0.0f)
        {
            g.setColour (fillCol);
            g.fillRoundedRectangle ((float) barX, (float) y + 3.0f,
                                    (float) barW * norm, 10.0f, 3.0f);
        }

        g.setColour (clip ? juce::Colour (0xffff6b6b) : juce::Colour (0xffcdd3e0));
        g.setFont (juce::Font (juce::FontOptions().withHeight (11.0f)));
        const juce::String txt = db <= -90.0f ? "-inf dB" : juce::String (db, 1) + " dB";
        g.drawText (txt, barX + barW + 8, y, 68, 16, juce::Justification::centredRight);
    };

    drawMeter ("IN",  displayInPeak,  398);
    drawMeter ("OUT", displayOutPeak, 420);
}

void JdxxChainsAudioProcessorEditor::resized()
{
    auto bounds = getLocalBounds().reduced (16);
    titleLabel.setBounds (bounds.removeFromTop (30));
    bounds.removeFromTop (6);

    auto controls = bounds.removeFromTop (32);
    modeBox.setBounds (controls.removeFromLeft (210));
    controls.removeFromLeft (12);
    gainSlider.setBounds (controls.removeFromLeft (240));
    controls.removeFromLeft (12);
    bypassButton.setBounds (controls.removeFromLeft (120));

    bounds.removeFromTop (10);
    roleLabel.setBounds (bounds.removeFromTop (22));

    // Stage toggles inside card (y = 136..380)
    int sy = 138;
    for (int i = 0; i < kMaxStages; ++i)
    {
        stageButtons[(size_t) i].setBounds (28, sy, getWidth() - 56, 26);
        sy += 27;
    }

    footerNote.setBounds (16, 444, getWidth() - 32, 24);
}
