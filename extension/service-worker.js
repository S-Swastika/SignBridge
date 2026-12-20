let activeTabId = null;
let recognitionSocket = null;
let letterBuffer = '';
let candidate = '';
let candidateFrames = 0;
let lastLetter = '';
let noHandFrames = 0;
let tabCaptureStreamId = '';

async function ensureOffscreen() {
  const contexts = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  if (!contexts.length) {
    await chrome.offscreen.createDocument({
      url: 'offscreen.html',
      reasons: ['USER_MEDIA'],
      justification: 'Capture sampled video-call frames for local sign recognition.',
    });
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'START_SIGNBRIDGE') {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
        if (!tab?.id) throw new Error('No active call tab was found.');
        activeTabId = tab.id;
        letterBuffer = '';
        candidate = '';
        candidateFrames = 0;
        lastLetter = '';
        noHandFrames = 0;
        await chrome.scripting.executeScript({ target: { tabId: activeTabId }, files: ['caption-overlay.js'] });
        await chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: '', status: 'Connecting to local recognizer…' });
        await ensureOffscreen();
        tabCaptureStreamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: activeTabId });
        await chrome.runtime.sendMessage({ type: 'OFFSCREEN_START', streamId: tabCaptureStreamId });
        recognitionSocket = new WebSocket('ws://127.0.0.1:8000/api/recognize/live');
        recognitionSocket.binaryType = 'arraybuffer';
        recognitionSocket.onopen = () => {
          chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: true, message: 'Connected · hold one A–Z sign in view' });
          chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status: 'SignBridge · recognizing letters' });
        };
        recognitionSocket.onmessage = (event) => {
          try {
            const result = JSON.parse(event.data);
            if (!result.detected || !result.label) {
              noHandFrames += 1;
              candidate = '';
              candidateFrames = 0;
              if (noHandFrames >= 3) lastLetter = '';
              return;
            }
            noHandFrames = 0;
            candidateFrames = candidate === result.label ? candidateFrames + 1 : 1;
            candidate = result.label;
            if (candidateFrames >= 4 && lastLetter !== candidate) {
              letterBuffer += candidate;
              lastLetter = candidate;
              chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status: 'Live ISL alphabet caption' });
            }
          } catch (error) {
            console.error('Invalid recognizer response', error);
          }
        };
        recognitionSocket.onerror = () => chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: 'Could not connect. Is FastAPI running on port 8000?' });
        recognitionSocket.onclose = () => chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: 'Recognition connection closed.' });
        sendResponse({ ok: true });
      } catch (error) {
        sendResponse({ ok: false, error: error.message || 'Could not start recognition.' });
      }
    })();
    return true;
  }
  if (message.type === 'OFFSCREEN_FRAME' && recognitionSocket?.readyState === WebSocket.OPEN) {
    const bytes = Uint8Array.from(atob(message.frame), (char) => char.charCodeAt(0));
    recognitionSocket.send(bytes);
  }
  if (message.type === 'STOP_SIGNBRIDGE') {
    recognitionSocket?.close();
    recognitionSocket = null;
    chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
    if (activeTabId) chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_REMOVE' });
    chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: 'Recognition stopped.' });
  }
  if (message.type === 'APPEND_SPACE') {
    letterBuffer += ' ';
    if (activeTabId) chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status: 'Live ISL alphabet caption' });
  }
  if (message.type === 'CLEAR_CAPTION') {
    letterBuffer = '';
    if (activeTabId) chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: '', status: 'Live ISL alphabet caption' });
  }
});
