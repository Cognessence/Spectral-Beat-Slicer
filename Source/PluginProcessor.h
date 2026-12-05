#pragma once

#include <JuceHeader.h>
#include <array>
#include <vector>
#include <cmath>

class SpectralBeatSlicerAudioProcessor : public juce::AudioProcessor
{
public:
    SpectralBeatSlicerAudioProcessor();
    ~SpectralBeatSlicerAudioProcessor() override = default;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}

    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState apvts;
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

private:
    static constexpr int fftOrder = 10; // 1024-point FFT
    static constexpr int fftSize = 1 << fftOrder;
    static constexpr int hopSize = fftSize / 4; // 256 samples (4x overlap)

    struct ChannelState
    {
        // Ring buffer for real-time audio slicing & stutters
        std::vector<float> sliceBuffer;
        int writePos = 0;
        int sliceStartPos = 0;
        double readPos = 0.0;
        double playbackRate = 1.0;
        bool reverseSlice = false;

        // Tempo-synced feedback delay state
        std::vector<float> fbBuffer;
        int fbWritePos = 0;
        float hpState = 0.0f;
        float lpState = 0.0f;

        // STFT overlap-add state for over-denoised hollow effect
        std::vector<float> fftInFifo;
        std::vector<float> fftOutAccum;
        std::vector<float> fftOutputRing;
        std::array<float, fftSize * 2> fftData {};
        int fifoIndex = 0;
        int outRingRead = 0;
        int outRingWrite = 0;
    };

    double currentSampleRate = 44100.0;
    double fallbackPpq = 0.0;

    // Step & quantized division state
    int currentStepIndex = 0;
    int activeDivIndex = 2; // default 1/16
    int queuedDivIndex = 2;
    bool hasQueuedDiv = false;
    int64_t nextBoundaryStep = 0;
    int stepSampleCounter = 0;
    int currentStepLengthSamples = 11025;

    // Glitch & spectral step triggers
    bool currentStepReverse = false;
    bool currentStepRetrigger = false;
    bool currentStepSpectralActive = false;
    uint32_t rngState = 0x5EED1234u;

    juce::dsp::FFT fft { fftOrder };
    juce::dsp::WindowingFunction<float> hannWindow { fftSize, juce::dsp::WindowingFunction<float>::hann, false };

    std::vector<ChannelState> channels;

    // Parameter pointers
    std::atomic<float>* baseDivParam = nullptr;
    std::atomic<float>* altDivParam = nullptr;
    std::atomic<float>* divMorphParam = nullptr;
    std::atomic<float>* snapModeParam = nullptr;
    std::atomic<float>* glitchDensityParam = nullptr;
    std::atomic<float>* reverseProbParam = nullptr;
    std::atomic<float>* gateTightnessParam = nullptr;
    std::atomic<float>* feedbackAmtParam = nullptr;
    std::atomic<float>* feedbackDivParam = nullptr;
    std::atomic<float>* spectralPushParam = nullptr;
    std::atomic<float>* spectralProbParam = nullptr;
    std::atomic<float>* mixParam = nullptr;

    static double divisionToBeats(int divIdx);
    static int divisionToFbSubdiv(int fbDivIdx);
    uint32_t nextRandom();
    void triggerNewStep(double bpm, int divIdx);
    void processSpectralFrame(ChannelState& ch, float pushAmt, bool active);
    float processFeedbackSample(ChannelState& ch, float inputSample, int delaySamples, float fbAmount);

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SpectralBeatSlicerAudioProcessor)
};
