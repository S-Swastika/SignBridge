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
      const w = Math.min(640, video.videoWidth), h = Math.round(video.videoHeight * w / video.videoWidth);
      const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
      canvas.getContext('2d').drawImage(video, 0, 0, w, h); pending = true;
      canvas.toBlob(async (blob) => {
        pending = false;
        if (blob) {
          // Chrome extension runtime messaging JSON-serializes message values;
          // encode the JPEG so binary frame bytes survive the service-worker hop.
          const reader = new FileReader();
          reader.onload = () => chrome.runtime.sendMessage({
            type: 'OFFSCREEN_FRAME',
            frame: String(reader.result).split(',')[1],
          });
          reader.readAsDataURL(blob);
        }
      }, 'image/jpeg', 0.7);
    }, 300);
  } catch (error) {
    chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: error.message || 'Tab capture failed.' });
  }
}
function stopCapture() { if (timer) clearInterval(timer); timer = null; stream?.getTracks().forEach((track) => track.stop()); stream = null; video.srcObject = null; }
