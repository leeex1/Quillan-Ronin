/*
    JDXX Chains — editor (v1.0.0): mode select, output gain, global bypass,
    per-stage bypass toggles (automatable), and live IN/OUT peak meters.
    AGPL-3.0. See LICENSE.
*/
#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>

class JdxxChainsAudioProcessor;

class JdxxChainsAudioProcessorEditor : public juce::AudioProcessorEditor,
                                       private juce::Timer
{
public:
    explicit JdxxChainsAudioProcessorEditor (JdxxChainsAudioProcessor&);
    ~JdxxChainsAudioProcessorEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    static constexpr int kMaxStages = 9;

    void updateChainView();
    void timerCallback() override;

    JdxxChainsAudioProcessor& processor;
    juce::Label titleLabel, roleLabel, footerNote;
    juce::ComboBox modeBox;
    juce::Slider gainSlider;
    juce::ToggleButton bypassButton;

    std::array<juce::ToggleButton, (size_t) kMaxStages> stageButtons;
    std::array<std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment>,
               (size_t) kMaxStages> stageAttachments;

    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> modeAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> gainAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttachment;

    int lastShownMode = -1;
    float displayInPeak  = 0.0f;
    float displayOutPeak = 0.0f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (JdxxChainsAudioProcessorEditor)
};
