document.addEventListener('DOMContentLoaded', () => {
    const startButton = document.getElementById('startButton');
    const statusDiv = document.getElementById('status');
    const resultDiv = document.getElementById('result');

    // --- CONFIGURATION ---
    // IMPORTANT: These parameters must match the Python script's parameters exactly.
    const SAMPLE_RATE = 22050;
    const DURATION = 2; // seconds
    const SAMPLES_PER_TRACK = SAMPLE_RATE * DURATION;
    const N_MELS = 128;
    const HOP_LENGTH = 512;
    const N_FFT = 2048;
    const DETECTION_THRESHOLD = -35; // dB threshold to detect a sound event

    // The classes must be in the same order as the model's output.
    // Check the `label_encoder.classes_` output from the Python script.
    const CLASSES = ['background_noise', 'dry_cough', 'wet_cough'];

    // Path to your converted model.json file.
    // Make sure you have a local server running or host the files online.
    const MODEL_PATH = './tfjs_model/model.json';

    let model;
    let audioContext;
    let stream;
    let isListening = false;

    // --- 1. LOAD THE TENSORFLOW.JS MODEL ---
    async function loadModel() {
        try {
            statusDiv.textContent = 'Loading AI Model...';
            model = await tf.loadLayersModel(MODEL_PATH);
            statusDiv.textContent = 'Model loaded. Press Start Analysis.';
            startButton.disabled = false;
        } catch (error) {
            console.error('Failed to load model:', error);
            statusDiv.textContent = 'Error: Could not load AI model. Check console.';
        }
    }

    // --- 2. START THE ANALYSIS PROCESS ---
    startButton.addEventListener('click', () => {
        if (!model) {
            statusDiv.textContent = 'Model not loaded yet.';
            return;
        }
        if (isListening) return;

        startListening();
    });

    async function startListening() {
        isListening = true;
        startButton.disabled = true;
        statusDiv.textContent = 'Listening... Please cough now.';
        resultDiv.textContent = '';

        try {
            audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SAMPLE_RATE });
            stream = await navigator.mediaDevices.getUserMedia({ audio: true });

            const source = audioContext.createMediaStreamSource(stream);
            const analyser = audioContext.createAnalyser();
            analyser.fftSize = 2048;
            analyser.minDecibels = -90;
            analyser.maxDecibels = -10;
            analyser.smoothingTimeConstant = 0.85;

            source.connect(analyser);

            const buffer = new Float32Array(SAMPLES_PER_TRACK);
            let bufferIndex = 0;
            let soundDetected = false;

            const scriptNode = audioContext.createScriptProcessor(4096, 1, 1);
            scriptNode.onaudioprocess = (event) => {
                const inputData = event.inputBuffer.getChannelData(0);

                // Check for sound event
                const dataArray = new Uint8Array(analyser.frequencyBinCount);
                analyser.getByteFrequencyData(dataArray);
                let sum = dataArray.reduce((a, b) => a + b, 0);
                let average = sum / dataArray.length;
                let averageDb = 20 * Math.log10(average / 255); // A simple approximation of dB

                if (averageDb > DETECTION_THRESHOLD && !soundDetected) {
                    soundDetected = true;
                    statusDiv.textContent = 'Cough detected! Capturing...';
                }

                // If sound is detected, start filling the buffer
                if (soundDetected) {
                    for (let i = 0; i < inputData.length; i++) {
                        if (bufferIndex < SAMPLES_PER_TRACK) {
                            buffer[bufferIndex++] = inputData[i];
                        } else {
                            // Buffer is full, stop listening and start analysis
                            stopListening(scriptNode, source);
                            analyzeCough(buffer);
                            return;
                        }
                    }
                }
            };

            source.connect(scriptNode);
            scriptNode.connect(audioContext.destination);

        } catch (err) {
            console.error('Error accessing microphone:', err);
            statusDiv.textContent = 'Error: Could not access microphone.';
            isListening = false;
            startButton.disabled = false;
        }
    }

    function stopListening(scriptNode, source) {
        if (isListening) {
            isListening = false;
            startButton.disabled = false;
            scriptNode.disconnect();
            source.disconnect();
            stream.getTracks().forEach(track => track.stop());
            audioContext.close();
        }
    }

    // --- 3. ANALYZE THE CAPTURED AUDIO ---
    async function analyzeCough(audioBuffer) {
        statusDiv.textContent = 'Analyzing...';

        // Use Meyda to extract the Mel Spectrogram
        const meydaAnalyzer = Meyda.createMeydaAnalyzer({
            audioContext: new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SAMPLE_RATE }),
            source: audioBuffer, // Meyda can't directly take a buffer like this. We need a workaround.
            bufferSize: N_FFT,
            featureExtractors: ["melSpectrogram"],
            hopSize: HOP_LENGTH,
            sampleRate: SAMPLE_RATE,
            callback: (features) => {
                // This callback-based approach is for real-time streams.
                // For a fixed buffer, we need to process it manually.
            }
        });

        // Workaround: Manually process buffer to get Mel Spectrogram
        const melSpectrogram = Meyda.extract("melSpectrogram", audioBuffer, {
            bufferSize: N_FFT,
            hopSize: HOP_LENGTH,
            nMelBands: N_MELS,
            sampleRate: SAMPLE_RATE
        });

        if (!melSpectrogram) {
            statusDiv.textContent = "Analysis failed. Couldn't extract features.";
            return;
        }

        // Convert power spectrogram to dB scale (approximating librosa's power_to_db)
        const logMelSpectrogram = melSpectrogram.map(band => {
            return band.map(value => {
                const db = 10 * Math.log10(value + 1e-6); // Add epsilon to avoid log(0)
                return db;
            });
        });

        // --- 4. PERFORM INFERENCE WITH THE MODEL ---
        const inputTensor = tf.tensor(logMelSpectrogram)
                                .reshape([1, logMelSpectrogram.length, logMelSpectrogram[0].length, 1]);

        try {
            const prediction = model.predict(inputTensor);
            const predictionData = await prediction.data();

            const maxProbIndex = prediction.argMax(-1).dataSync()[0];
            const predictedClass = CLASSES[maxProbIndex];
            const confidence = predictionData[maxProbIndex] * 100;

            resultDiv.textContent = `Result: ${predictedClass.replace('_', ' ')} (${confidence.toFixed(1)}%)`;
            statusDiv.textContent = 'Analysis complete. Press Start to try again.';

        } catch (error) {
            console.error('Prediction failed:', error);
            statusDiv.textContent = 'Error during analysis. Check console.';
        } finally {
            inputTensor.dispose();
        }
    }

    // Initialize the application
    startButton.disabled = true;
    loadModel();
});
