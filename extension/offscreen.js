import { FilesetResolver, HandLandmarker } from './vendor/mediapipe/vision_bundle.mjs';
import { featuresForResult } from './landmark-features.js';

const video = document.querySelector('#source');
let stream = null;
let timer = null;
let pending = false;
let handLandmarkerPromise = null;
let landmarkerUnavailable = false;
let lastVideoTime = -1;

async function getHandLandmarker() {
  if (landmarkerUnavailable) return null;
  if (!handLandmarkerPromise) {
    handLandmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(chrome.runtime.getURL('vendor/mediapipe/wasm'));
      const modelAssetPath = chrome.runtime.getURL('assets/hand_landmarker.task');
      try {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath, delegate: 'GPU' },
          runningMode: 'VIDEO',
          numHands: 2,
        });
      } catch {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath, delegate: 'CPU' },
          runningMode: 'VIDEO',
          numHands: 2,
        });
      }
    })().catch((error) => {
      console.warn('Browser HandLandmarker unavailable, falling back to JPEG frames:', error);
      landmarkerUnavailable = true;
      return null;
    });
  }
  return handLandmarkerPromise;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === 'OFFSCREEN_START') {
    startCapture(message).then(
      (info) => sendResponse({ ok: true, ...info }),
      (error) => sendResponse({ ok: false, error: error?.message || 'Capture failed.' }),
    );
    return true;
  }
  if (message.type === 'OFFSCREEN_STOP') {
    stopCapture();
    sendResponse({ ok: true });
    return true;
  }
});

async function openMediaStream({ source = 'camera', streamId = '' }) {
  if (source === 'camera') {
    try {
      const camStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      });
      return { mediaStream: camStream, activeSource: 'camera' };
    } catch (camError) {
      if (!streamId) throw camError;
      console.warn('Camera capture unavailable, falling back to tab capture:', camError);
    }
  }
  const tabStream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } },
  });
  return { mediaStream: tabStream, activeSource: 'tab' };
}

async function sendJpegFallback() {
  const w = Math.min(480, video.videoWidth);
  const h = Math.round((video.videoHeight * w) / video.videoWidth);
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  canvas.getContext('2d').drawImage(video, 0, 0, w, h);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.58));
  if (!blob) return;
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
  await chrome.runtime.sendMessage({ type: 'OFFSCREEN_FRAME', frame: dataUrl.split(',')[1] });
}

async function startCapture(options) {
  stopCapture();
  const { mediaStream, activeSource } = await openMediaStream(options);
  stream = mediaStream;
  video.srcObject = stream;
  await video.play();
  lastVideoTime = -1;

  const detector = await getHandLandmarker();
  const usingLandmarks = Boolean(detector);

  timer = setInterval(async () => {
    if (pending || !video.videoWidth || video.readyState < 2) return;
    pending = true;
    try {
      if (detector) {
        const now = performance.now();
        if (video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;
          const result = detector.detectForVideo(video, now);
          const { vector, detectedHands } = featuresForResult(result);
          await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_LANDMARK_FRAME',
            vector,
            detectedHands,
          });
        }
      } else {
        await sendJpegFallback();
      }
    } catch (error) {
      console.error('Frame capture loop error:', error);
    } finally {
      pending = false;
    }
  }, usingLandmarks ? 65 : 80);

  return { activeSource, usingLandmarks };
}

function stopCapture() {
  if (timer) clearInterval(timer);
  timer = null;
  pending = false;
  lastVideoTime = -1;
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
}
