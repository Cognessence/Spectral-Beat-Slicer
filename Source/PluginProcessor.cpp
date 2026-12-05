#include "PluginProcessor.h"
#include <algorithm>

SpectralBeatSlicerAudioProcessor::SpectralBeatSlicerAudioProcessor()
    : AudioProcessor(BusesProperties()
                     .withInput("Input", juce::AudioChannelSet::stereo(), true)
                     .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts(*this, nullptr, "SpectralBeatSlicerParams", createParameterLayout())
{
    baseDivParam = apvts.getRawParameterValue("baseDiv");
    altDivParam = apvts.getRawParameterValue("altDiv");
    divMorphParam = apvts.getRawParameterValue("divMorph");
    snapModeParam = apvts.getRawParameterValue("snapMode");
    glitchDensityParam = apvts.getRawParameterValue("glitchDensity");
    reverseProbParam = apvts.getRawParameterValue("reverseProb");
    gateTightnessParam = apvts.getRawParameterValue("gateTightness");
    feedbackAmtParam = apvts.getRawParameterValue("feedbackAmt");
    feedbackDivParam = apvts.getRawParameterValue("feedbackDiv");
    spectralPushParam = apvts.getRawParameterValue("spectralPush");
    spectralProbParam = apvts.getRawParameterValue("spectralProb");
    mixParam = apvts.getRawParameterValue("mix");
}

juce::AudioProcessorValueTreeState::ParameterLayout SpectralBeatSlicerAudioProcessor::createParameterLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    const juce::StringArray divisions {
        "1/2", "1/4", "1/8", "1/8T", "1/16", "1/16T", "1/32", "1/64", "1/128"
    };

    layout.add(std::make_unique<juce::AudioParameterChoice>("baseDiv", "Base Division", divisions, 4));
    layout.add(std::make_unique<juce::AudioParameterChoice>("altDiv", "Alt Division", divisions, 7));
    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "divMorph", "Alt Div Switch Chance", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.35f));

    const juce::StringArray snapModes { "Next Step", "Next Beat", "Next Bar" };
    layout.add(std::make_unique<juce::AudioParameterChoice>("snapMode", "Div Switch Quantize", snapModes, 1));

    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "glitchDensity", "Glitch / Retrigger", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.45f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "reverseProb", "Reverse Chop", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.20f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "gateTightness", "Rhythmic Tightness", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.80f));

    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "feedbackAmt", "Synced Wild Feedback", juce::NormalisableRange<float>(0.0f, 0.92f, 0.01f), 0.35f));

    const juce::StringArray fbDivs { "1/8", "1/16", "1/16T", "1/32", "1/64" };
    layout.add(std::make_unique<juce::AudioParameterChoice>("feedbackDiv", "Feedback Sync Div", fbDivs, 3));

    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "spectralPush", "Hollow Denoise Push", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.70f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "spectralProb", "Hollow Step Chance", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.40f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(
        "mix", "Mix", juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 1.0f));

    return layout;
}

double SpectralBeatSlicerAudioProcessor::divisionToBeats(int divIdx)
{
    switch (divIdx)
    {
        case 0: return 2.0;        // 1/2
        case 1: return 1.0;        // 1/4
        case 2: return 0.5;        // 1/8
        case 3: return 1.0 / 3.0;  // 1/8T
        case 4: return 0.25;       // 1/16
        case 5: return 1.0 / 6.0;  // 1/16T
        case 6: return 0.125;      // 1/32
        case 7: return 0.0625;     // 1/64
        case 8: return 0.03125;    // 1/128
        default: return 0.25;
    }
}

int SpectralBeatSlicerAudioProcessor::divisionToFbSubdiv(int fbDivIdx)
{
    // Steps per quarter note
    switch (fbDivIdx)
    {
        case 0: return 2;  // 1/8
        case 1: return 4;  // 1/16
        case 2: return 6;  // 1/16T
        case 3: return 8;  // 1/32
        case 4: return 16; // 1/64
        default: return 8;
    }
}

uint32_t SpectralBeatSlicerAudioProcessor::nextRandom()
{
    rngState ^= rngState << 13;
    rngState ^= rngState >> 17;
    rngState ^= rngState << 5;
    return rngState;
}

void SpectralBeatSlicerAudioProcessor::prepareToPlay(double sampleRate, int)
{
    currentSampleRate = sampleRate > 0.0 ? sampleRate : 44100.0;
    const int numCh = juce::jmax(2, getTotalNumInputChannels());
    const int sliceBufLen = static_cast<int>(currentSampleRate * 4.0) + 16;
    const int fbBufLen = static_cast<int>(currentSampleRate * 4.0) + 16;
    const int fftRingLen = fftSize * 4;

    channels.clear();
    channels.resize(static_cast<size_t>(numCh));

    for (auto& ch : channels)
    {
        ch.sliceBuffer.assign(static_cast<size_t>(sliceBufLen), 0.0f);
        ch.fbBuffer.assign(static_cast<size_t>(fbBufLen), 0.0f);
        ch.fftInFifo.assign(fftSize, 0.0f);
        ch.fftOutAccum.assign(fftSize, 0.0f);
        ch.fftOutputRing.assign(static_cast<size_t>(fftRingLen), 0.0f);
        ch.fftData.fill(0.0f);
    }

    currentStepIndex = 0;
    activeDivIndex = baseDivParam ? static_cast<int>(baseDivParam->load()) : 4;
    queuedDivIndex = activeDivIndex;
    hasQueuedDiv = false;
    nextBoundaryStep = 0;
    stepSampleCounter = 0;
    fallbackPpq = 0.0;
}

bool SpectralBeatSlicerAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::mono()
        && layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    return layouts.getMainOutputChannelSet() == layouts.getMainInputChannelSet();
}

void SpectralBeatSlicerAudioProcessor::triggerNewStep(double bpm, int divIdx)
{
    const double beatsPerStep = divisionToBeats(divIdx);
    const double samplesPerBeat = (60.0 / juce::jmax(30.0, bpm)) * currentSampleRate;
    currentStepLengthSamples = juce::jmax(16, static_cast<int>(std::round(beatsPerStep * samplesPerBeat)));

    const float glitchDens = glitchDensityParam ? glitchDensityParam->load() : 0.45f;
    const float revProb = reverseProbParam ? reverseProbParam->load() : 0.20f;
    const float specProb = spectralProbParam ? spectralProbParam->load() : 0.40f;

    const float r1 = static_cast<float>(nextRandom()) / static_cast<float>(UINT32_MAX);
    const float r2 = static_cast<float>(nextRandom()) / static_cast<float>(UINT32_MAX);
    const float r3 = static_cast<float>(nextRandom()) / static_cast<float>(UINT32_MAX);

    currentStepRetrigger = (r1 < glitchDens);
    currentStepReverse = (r2 < revProb);
    currentStepSpectralActive = (r3 < specProb);

    for (auto& ch : channels)
    {
        const int bufLen = static_cast<int>(ch.sliceBuffer.size());
        if (bufLen > 0)
        {
            if (! currentStepRetrigger)
            {
                ch.sliceStartPos = (ch.writePos - currentStepLengthSamples + bufLen) % bufLen;
            }
            ch.reverseSlice = currentStepReverse;
            ch.readPos = ch.reverseSlice
                ? static_cast<double>((ch.sliceStartPos + currentStepLengthSamples) % bufLen)
                : static_cast<double>(ch.sliceStartPos);
            ch.playbackRate = 1.0;
        }
    }
}

void SpectralBeatSlicerAudioProcessor::processSpectralFrame(ChannelState& ch, float pushAmt, bool active)
{
    // Copy FIFO into FFT workspace and apply Hann window
    std::copy(ch.fftInFifo.begin(), ch.fftInFifo.end(), ch.fftData.begin());
    std::fill(ch.fftData.begin() + fftSize, ch.fftData.end(), 0.0f);
    hannWindow.multiplyWithWindowingTable(ch.fftData.data(), fftSize);

    fft.performRealOnlyForwardTransform(ch.fftData.data());

    if (active && pushAmt > 0.001f)
    {
        // Aggressive spectral gating: suppresses moderate/low bins hard, leaving
        // narrow resonant/tonal peaks with a hollow, over-denoised spectral floor.
        float maxMag = 1e-6f;
        const int numBins = fftSize / 2;

        for (int b = 1; b < numBins; ++b)
        {
            const float re = ch.fftData[static_cast<size_t>(b * 2)];
            const float im = ch.fftData[static_cast<size_t>(b * 2 + 1)];
            const float mag = std::sqrt(re * re + im * im);
            if (mag > maxMag)
                maxMag = mag;
        }

        // Threshold scales aggressively with pushAmt
        const float relThresh = maxMag * (0.04f + 0.42f * pushAmt * pushAmt);
        const float floorGain = 0.0015f + 0.025f * (1.0f - pushAmt);

        for (int b = 1; b < numBins; ++b)
        {
            float& re = ch.fftData[static_cast<size_t>(b * 2)];
            float& im = ch.fftData[static_cast<size_t>(b * 2 + 1)];
            const float mag = std::sqrt(re * re + im * im);

            float gain = 1.0f;
            if (mag < relThresh)
            {
                const float ratio = juce::jlimit(0.0f, 1.0f, mag / juce::jmax(1e-7f, relThresh));
                // Steep cubic gate curve creates hollow "denoiser over-push" artifacts
                const float gateCurve = ratio * ratio * ratio;
                gain = floorGain + (1.0f - floorGain) * gateCurve;
            }

            re *= gain;
            im *= gain;
        }
    }

    fft.performRealOnlyInverseTransform(ch.fftData.data());
    hannWindow.multiplyWithWindowingTable(ch.fftData.data(), fftSize);

    // 4x overlap-add normalization factor for Hann window is ~2.0 / 3.0 per hop
    const float olaScale = 2.0f / 3.0f;
    const int ringLen = static_cast<int>(ch.fftOutputRing.size());

    for (int i = 0; i < fftSize; ++i)
    {
        ch.fftOutAccum[static_cast<size_t>(i)] += ch.fftData[static_cast<size_t>(i)] * olaScale;
    }

    for (int h = 0; h < hopSize; ++h)
    {
        ch.fftOutputRing[static_cast<size_t>(ch.outRingWrite)] = ch.fftOutAccum[static_cast<size_t>(h)];
        ch.outRingWrite = (ch.outRingWrite + 1) % ringLen;
    }

    // Shift accumulator left by hopSize
    std::move(ch.fftOutAccum.begin() + hopSize, ch.fftOutAccum.end(), ch.fftOutAccum.begin());
    std::fill(ch.fftOutAccum.end() - hopSize, ch.fftOutAccum.end(), 0.0f);
}

float SpectralBeatSlicerAudioProcessor::processFeedbackSample(ChannelState& ch, float inputSample, int delaySamples, float fbAmount)
{
    const int bufLen = static_cast<int>(ch.fbBuffer.size());
    const int clampedDelay = juce::jlimit(64, bufLen - 4, delaySamples);
    const int readIdx = (ch.fbWritePos - clampedDelay + bufLen) % bufLen;
    const float delayed = ch.fbBuffer[static_cast<size_t>(readIdx)];

    // High-pass & low-pass damping inside feedback loop to prevent sub runaway & harsh screech
    const float hpAlpha = 1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * 110.0f / static_cast<float>(currentSampleRate));
    ch.hpState += hpAlpha * (delayed - ch.hpState);
    const float hpOut = delayed - ch.hpState;

    const float lpAlpha = 1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * 7800.0f / static_cast<float>(currentSampleRate));
    ch.lpState += lpAlpha * (hpOut - ch.lpState);

    // Soft-clipping loop keeps wild feedback musical and controlled
    const float driven = std::tanh((inputSample + ch.lpState * fbAmount) * 1.35f);
    ch.fbBuffer[static_cast<size_t>(ch.fbWritePos)] = driven;
    ch.fbWritePos = (ch.fbWritePos + 1) % bufLen;

    return ch.lpState;
}

void SpectralBeatSlicerAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int numChannels = juce::jmin(buffer.getNumChannels(), static_cast<int>(channels.size()));
    const int numSamples = buffer.getNumSamples();
    if (numChannels <= 0 || numSamples <= 0)
        return;

    double bpm = 120.0;
    double ppqPos = fallbackPpq;
    bool isPlaying = true;

    if (auto* playHead = getPlayHead())
    {
        if (auto posInfo = playHead->getPosition())
        {
            if (posInfo->getBpm().hasValue())
                bpm = juce::jlimit(30.0, 300.0, *posInfo->getBpm());
            if (posInfo->getPpqPosition().hasValue())
                ppqPos = *posInfo->getPpqPosition();
            isPlaying = posInfo->getIsPlaying();
        }
    }

    const int baseDiv = baseDivParam ? static_cast<int>(baseDivParam->load()) : 4;
    const int altDiv = altDivParam ? static_cast<int>(altDivParam->load()) : 7;
    const float morphChance = divMorphParam ? divMorphParam->load() : 0.35f;
    const int snapMode = snapModeParam ? static_cast<int>(snapModeParam->load()) : 1;
    const float tightness = gateTightnessParam ? gateTightnessParam->load() : 0.80f;
    const float fbAmt = feedbackAmtParam ? feedbackAmtParam->load() : 0.35f;
    const int fbDivIdx = feedbackDivParam ? static_cast<int>(feedbackDivParam->load()) : 3;
    const float specPush = spectralPushParam ? spectralPushParam->load() : 0.70f;
    const float mix = mixParam ? mixParam->load() : 1.0f;

    const double samplesPerBeat = (60.0 / bpm) * currentSampleRate;
    const int fbDelaySamples = juce::jmax(64, static_cast<int>(samplesPerBeat / static_cast<double>(divisionToFbSubdiv(fbDivIdx))));

    for (int sampleIdx = 0; sampleIdx < numSamples; ++sampleIdx)
    {
        const double samplePpq = ppqPos + (static_cast<double>(sampleIdx) / samplesPerBeat);
        const double activeBeats = divisionToBeats(activeDivIndex);
        const int64_t gridStepIndex = static_cast<int64_t>(std::floor(samplePpq / activeBeats));

        // Decide desired division for upcoming quantized boundary
        const float rDiv = static_cast<float>(nextRandom()) / static_cast<float>(UINT32_MAX);
        const int desiredDiv = (rDiv < morphChance) ? altDiv : baseDiv;
        if (desiredDiv != activeDivIndex)
        {
            queuedDivIndex = desiredDiv;
            hasQueuedDiv = true;
        }

        bool stepBoundaryHit = false;
        if (gridStepIndex != static_cast<int64_t>(currentStepIndex))
        {
            currentStepIndex = static_cast<int>(gridStepIndex);
            stepSampleCounter = 0;
            stepBoundaryHit = true;

            // Check if we reached a quantized boundary (step, beat, or 4-beat bar)
            const double beatPos = std::fmod(samplePpq, 1.0);
            const double barPos = std::fmod(samplePpq, 4.0);
            const double stepWindowBeats = activeBeats * 1.01;

            bool snapNow = false;
            if (snapMode == 0) // Next Step
                snapNow = true;
            else if (snapMode == 1) // Next Beat
                snapNow = (beatPos < stepWindowBeats);
            else // Next Bar (4 beats)
                snapNow = (barPos < stepWindowBeats);

            if (hasQueuedDiv && snapNow)
            {
                activeDivIndex = queuedDivIndex;
                hasQueuedDiv = false;
            }

            triggerNewStep(bpm, activeDivIndex);
        }

        // Micro-fade envelope at slice start/end to preserve rhythmic punch without clicks
        const float stepProgress = juce::jlimit(0.0f, 1.0f,
            static_cast<float>(stepSampleCounter) / static_cast<float>(juce::jmax(1, currentStepLengthSamples)));
        const int fadeLen = juce::jmin(currentStepLengthSamples / 4, static_cast<int>(currentSampleRate * 0.004));
        float sliceEnv = 1.0f;
        if (fadeLen > 1 && tightness > 0.05f)
        {
            if (stepSampleCounter < fadeLen)
                sliceEnv = static_cast<float>(stepSampleCounter) / static_cast<float>(fadeLen);
            else if (stepSampleCounter > currentStepLengthSamples - fadeLen)
                sliceEnv = static_cast<float>(currentStepLengthSamples - stepSampleCounter) / static_cast<float>(fadeLen);
            sliceEnv = juce::jlimit(0.0f, 1.0f, sliceEnv * tightness + (1.0f - tightness));
        }

        for (int chIdx = 0; chIdx < numChannels; ++chIdx)
        {
            auto& ch = channels[static_cast<size_t>(chIdx)];
            float* chData = buffer.getWritePointer(chIdx);
            const float dry = chData[sampleIdx];

            // Record incoming audio into circular slice buffer
            const int sliceLen = static_cast<int>(ch.sliceBuffer.size());
            ch.sliceBuffer[static_cast<size_t>(ch.writePos)] = dry;
            ch.writePos = (ch.writePos + 1) % sliceLen;

            // Read sliced audio (or pass live if transport is stopped and user prefers)
            float sliced = dry;
            if (isPlaying || stepBoundaryHit)
            {
                const int idx0 = juce::jlimit(0, sliceLen - 1, static_cast<int>(ch.readPos) % sliceLen);
                sliced = ch.sliceBuffer[static_cast<size_t>(idx0)] * sliceEnv;

                if (ch.reverseSlice)
                {
                    ch.readPos -= ch.playbackRate;
                    if (ch.readPos < 0.0)
                        ch.readPos += static_cast<double>(sliceLen);
                }
                else
                {
                    ch.readPos += ch.playbackRate;
                    if (ch.readPos >= static_cast<double>(sliceLen))
                        ch.readPos -= static_cast<double>(sliceLen);
                }
            }

            // Push into STFT FIFO for over-denoised hollow step shaping
            ch.fftInFifo[static_cast<size_t>(ch.fifoIndex++)] = sliced;
            if (ch.fifoIndex >= fftSize)
            {
                ch.fifoIndex = 0;
                processSpectralFrame(ch, specPush, currentStepSpectralActive);
            }

            const int ringLen = static_cast<int>(ch.fftOutputRing.size());
            const float spectralOut = ch.fftOutputRing[static_cast<size_t>(ch.outRingRead)];
            ch.outRingRead = (ch.outRingRead + 1) % ringLen;

            const float activeSliceSignal = currentStepSpectralActive ? spectralOut : sliced;

            // Tempo-synced ear-safe wild feedback loop
            const float fbOut = processFeedbackSample(ch, activeSliceSignal, fbDelaySamples, fbAmt);
            const float wet = activeSliceSignal + fbOut * (fbAmt * 0.65f);

            // Final dry/wet blend + hard ear-safety ceiling (-1.0 dB ~ 0.891)
            const float outSample = dry * (1.0f - mix) + wet * mix;
            chData[sampleIdx] = juce::jlimit(-0.891f, 0.891f, outSample);
        }

        ++stepSampleCounter;
    }

    fallbackPpq += static_cast<double>(numSamples) / samplesPerBeat;
}

juce::AudioProcessorEditor* SpectralBeatSlicerAudioProcessor::createEditor()
{
    return new juce::GenericAudioProcessorEditor(*this);
}

void SpectralBeatSlicerAudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    std::unique_ptr<juce::XmlElement> xml(state.createXml());
    copyXmlToBinary(*xml, destData);
}

void SpectralBeatSlicerAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xmlState(getXmlFromBinary(data, sizeInBytes));
    if (xmlState != nullptr && xmlState->hasTagName(apvts.state.getType()))
        apvts.replaceState(juce::ValueTree::fromXml(*xmlState));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new SpectralBeatSlicerAudioProcessor();
}
