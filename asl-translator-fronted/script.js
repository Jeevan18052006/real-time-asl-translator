const video = document.getElementById('webcam');
const detectedText = document.getElementById('detected-text');
const speakBtn = document.getElementById('speak-btn');
const API_BASE = getApiBase();

let isSending = false;
let captureLoopStarted = false;
let lastResult = 'Waiting for gesture...';
let lastRequestAt = 0;
const CAPTURE_INTERVAL_MS = 180;
const MAX_FRAME_WIDTH = 320;

function getApiBase() {
    if (window.location.protocol === 'file:' || window.location.origin === 'null') {
        return 'http://127.0.0.1:5000';
    }

    if (window.location.port && window.location.port !== '5000') {
        return 'http://127.0.0.1:5000';
    }

    return window.location.origin;
}

navigator.mediaDevices
    .getUserMedia({ video: true })
    .then((stream) => {
        video.srcObject = stream;
        video.addEventListener('loadeddata', startCaptureLoop, { once: true });
    })
    .catch((err) => {
        detectedText.textContent = 'Webcam access failed';
        console.error('Error accessing webcam:', err);
    });

function startCaptureLoop() {
    if (captureLoopStarted) {
        return;
    }

    captureLoopStarted = true;
    tickCaptureLoop();
}

function tickCaptureLoop() {
    captureAndSend().finally(() => {
        window.setTimeout(tickCaptureLoop, CAPTURE_INTERVAL_MS);
    });
}

async function captureAndSend() {
    if (isSending || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        return Promise.resolve();
    }

    const now = Date.now();
    if (now - lastRequestAt < CAPTURE_INTERVAL_MS - 20) {
        return Promise.resolve();
    }

    isSending = true;
    lastRequestAt = now;

    const canvas = document.createElement('canvas');
    const scale = Math.min(1, MAX_FRAME_WIDTH / video.videoWidth);
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const dataURL = canvas.toDataURL('image/jpeg', 0.65);

    try {
        const response = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: dataURL })
        });

        const result = await response.json();

        if (!response.ok) {
            detectedText.textContent = result.error || 'Prediction failed';
            return;
        }

        const nextText = result.text || result.message || 'No gesture detected';
        detectedText.textContent = nextText;
        lastResult = nextText;
    } catch (err) {
        detectedText.textContent = lastResult.includes('gesture') ? `Backend connection failed (${API_BASE})` : lastResult;
        console.error('Error sending image to backend:', err);
    } finally {
        isSending = false;
    }
}

speakBtn.addEventListener('click', () => {
    const text = detectedText.textContent;
    if (text && text !== 'No gesture detected' && text !== 'Waiting for gesture...') {
        const utterance = new SpeechSynthesisUtterance(text);
        speechSynthesis.speak(utterance);
    }
});
