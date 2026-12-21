let activeTabId = null;
let recognitionSocket = null;
let captionSocket = null;
let letterBuffer = '';
let candidate = '';
let candidateFrames = 0;
let lastLetter = '';
let noHandFrames = 0;
let frameInFlight = false;
let captionRoomId = '';

async function callRoomId(callUrl) {
  const url = new URL(callUrl);
  const normalized = `${url.origin}${url.pathname.replace(/\/$/, '')}`;
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(normalized));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function ensureOffscreen() {
  const contexts = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  if (!contexts.length) {
    await chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['USER_MEDIA'], justification: 'Capture sampled video-call frames for local sign recognition.' });
  }
}

async function showCaptionOverlay(tabId, status = 'Waiting for live captions…') {
  await chrome.scripting.executeScript({ target: { tabId }, files: ['caption-overlay.js'] });
  await chrome.tabs.sendMessage(tabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status });
}

async function joinCallCaptions(tab) {
  if (!tab?.id || !tab.url || !/^https?:/.test(tab.url)) throw new Error('Open your video call first, then enable SignBridge.');
  activeTabId = tab.id;
  await showCaptionOverlay(tab.id);
  const roomId = await callRoomId(tab.url);
  if (captionSocket?.readyState === WebSocket.OPEN && captionRoomId === roomId) return;
  captionSocket?.close();
  captionRoomId = roomId;
  captionSocket = new WebSocket(`ws://127.0.0.1:8000/api/captions/auto/${roomId}`);
  const socket = captionSocket;
  captionSocket.onmessage = (event) => {
    try {
      const message = JSON.parse(event.data);
      if (message.type === 'caption' && activeTabId) {
        letterBuffer = String(message.text || '');
        chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status: 'Live caption from SignBridge' });
      }
    } catch (error) { console.error('Invalid shared caption', error); }
  };
  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Caption server did not respond. Is the SignBridge backend running?')), 5000);
    socket.addEventListener('open', () => { clearTimeout(timeout); resolve(); }, { once: true });
    socket.addEventListener('error', () => { clearTimeout(timeout); reject(new Error('Caption sharing needs the SignBridge server.')); }, { once: true });
    socket.addEventListener('close', () => { clearTimeout(timeout); reject(new Error('Caption server closed the connection.')); }, { once: true });
  });
  chrome.runtime.sendMessage({ type: 'CAPTION_RELAY_STATE', connected: true, message: 'Connected to this call’s caption room.' });
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'JOIN_AUTO_CAPTIONS') {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
        await joinCallCaptions(tab);
        sendResponse({ ok: true });
      } catch (error) { sendResponse({ ok: false, error: error.message || 'Could not join captions.' }); }
    })();
    return true;
  }
  if (message.type === 'START_SIGNBRIDGE') {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
        if (!tab?.id) throw new Error('No active call tab was found.');
        letterBuffer = '';
        candidate = '';
        candidateFrames = 0;
        lastLetter = '';
        noHandFrames = 0;
        frameInFlight = false;
        await joinCallCaptions(tab);
        await ensureOffscreen();
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: activeTabId });
        await chrome.runtime.sendMessage({ type: 'OFFSCREEN_START', streamId });
        recognitionSocket?.close();
        recognitionSocket = new WebSocket('ws://127.0.0.1:8000/api/recognize/live');
        recognitionSocket.binaryType = 'arraybuffer';
        recognitionSocket.onopen = () => {
          chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: true, message: 'Connected · hold one A–Z sign in view' });
          chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status: 'SignBridge · recognizing letters' });
          if (captionSocket?.readyState === WebSocket.OPEN) captionSocket.send(JSON.stringify({ type: 'caption', text: letterBuffer }));
        };
        recognitionSocket.onmessage = (event) => {
          frameInFlight = false;
          try {
            const result = JSON.parse(event.data);
            if (!result.detected || !result.label) {
              noHandFrames += 1; candidate = ''; candidateFrames = 0;
              if (noHandFrames >= 3) lastLetter = '';
              return;
            }
            noHandFrames = 0;
            candidateFrames = candidate === result.label ? candidateFrames + 1 : 1;
            candidate = result.label;
            const neededFrames = Number(result.confidence_margin) >= 1 ? 2 : 4;
            if (candidateFrames >= neededFrames && lastLetter !== candidate) {
              letterBuffer += candidate;
              lastLetter = candidate;
              chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status: 'Live ISL alphabet caption' });
              if (captionSocket?.readyState === WebSocket.OPEN) captionSocket.send(JSON.stringify({ type: 'caption', text: letterBuffer }));
            }
          } catch (error) { console.error('Invalid recognizer response', error); }
        };
        recognitionSocket.onerror = () => chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: 'Could not connect. Is FastAPI running on port 8000?' });
        recognitionSocket.onclose = () => chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: 'Recognition connection closed.' });
        sendResponse({ ok: true });
      } catch (error) { sendResponse({ ok: false, error: error.message || 'Could not start recognition.' }); }
    })();
    return true;
  }
  if (message.type === 'OFFSCREEN_FRAME' && recognitionSocket?.readyState === WebSocket.OPEN) {
    if (!frameInFlight) {
      const bytes = Uint8Array.from(atob(message.frame), (char) => char.charCodeAt(0));
      frameInFlight = true;
      recognitionSocket.send(bytes);
    }
    sendResponse({ accepted: true });
    return true;
  }
  if (message.type === 'STOP_SIGNBRIDGE') {
    recognitionSocket?.close(); recognitionSocket = null;
    captionSocket?.close(); captionSocket = null; captionRoomId = '';
    chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' });
    if (activeTabId) chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_REMOVE' });
    chrome.runtime.sendMessage({ type: 'RECOGNITION_STATE', running: false, message: 'Recognition stopped.' });
  }
  if (message.type === 'APPEND_SPACE') {
    letterBuffer += ' ';
    if (activeTabId) chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status: 'Live ISL alphabet caption' });
    if (captionSocket?.readyState === WebSocket.OPEN) captionSocket.send(JSON.stringify({ type: 'caption', text: letterBuffer }));
  }
  if (message.type === 'CLEAR_CAPTION') {
    letterBuffer = '';
    if (activeTabId) chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_CAPTION', text: '', status: 'Live ISL alphabet caption' });
    if (captionSocket?.readyState === WebSocket.OPEN) captionSocket.send(JSON.stringify({ type: 'caption', text: '' }));
  }
});
