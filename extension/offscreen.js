const video = document.querySelector('#source');
let stream = null;
let timer = null;
let pending = false;
chrome.runtime.onMessage.addListener((message) => {
  if (message.type === 'OFFSCREEN_START') startCapture(message.streamId);
  if (message.type === 'OFFSCREEN_STOP') stopCapture();
});
async function startCapture(streamId) {
  stopCapture();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } } });
    video.srcObject = stream;
    await video.play();
    timer = setInterval(() => {
      if (pending || !video.videoWidth) return;
      const w = Math.min(480, video.videoWidth), h = Math.round(video.videoHeight * w / video.videoWidth);
      const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
      canvas.getContext('2d').drawImage(video, 0, 0, w, h); pending = true;
      canvas.toBlob(async (blob) => {
        if (!blob) { pending = false; return; }
        try {
          // Chrome extension runtime messaging JSON-serializes message values;
          // encode the JPEG so binary frame bytes survive the service-worker hop.
          const dataUrl = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result));
            reader.onerror = () => reject(reader.error);
            reader.readAsDataURL(blob);
          });
          await chrome.runtime.sendMessage({ type: 'OFFSCREEN_FRAME', frame: dataUrl.split(',')[1] });
        } finally { pending = false; }
      }, 'image/jpeg', 0.58);
    }, 140);
  } catch (error) {
    chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: error.message || 'Tab capture failed.' });
  }
}
function stopCapture() { if (timer) clearInterval(timer); timer = null; stream?.getTracks().forEach((track) => track.stop()); stream = null; video.srcObject = null; }
