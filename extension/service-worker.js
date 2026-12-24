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
let recognitionMode = 'words';
let isRunning = false;
let isPaused = false;
let captionsVisible = false;
let pendingInviteResolve = null;

function notifyPopup(payload) {
  chrome.runtime.sendMessage(payload).catch(() => {});
}

async function callRoomId(callUrl) {
  const url = new URL(callUrl);
  const normalized = `${url.origin}${url.pathname.replace(/\/$/, '')}`;
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(normalized));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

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

async function sendToOverlay(tabId, payload) {
  if (!tabId) return;
  try {
    await chrome.tabs.sendMessage(tabId, payload);
  } catch {
    await chrome.scripting.executeScript({ target: { tabId }, files: ['caption-overlay.js'] });
    await chrome.tabs.sendMessage(tabId, payload);
  }
}

async function showCaptionOverlay(tabId, status = 'Waiting for live captions…') {
  await chrome.scripting.executeScript({ target: { tabId }, files: ['caption-overlay.js'] });
  await chrome.tabs.sendMessage(tabId, { type: 'SIGNBRIDGE_CAPTION', text: letterBuffer, status });
}

function currentCaptionStatus() {
  if (isPaused) return 'SignBridge · paused';
  return recognitionMode === 'words'
    ? 'Live ISL word caption · 590-word vocabulary'
    : 'Live ISL alphabet caption';
}

async function joinCallCaptions(tab, { showOverlay = true } = {}) {
  if (!tab?.id || !tab.url || !/^https?:/.test(tab.url)) {
    throw new Error('Open your video call first, then enable SignBridge.');
  }
  activeTabId = tab.id;
  if (showOverlay) {
    captionsVisible = true;
    await showCaptionOverlay(tab.id);
  }
  const roomId = await callRoomId(tab.url);
  if (captionSocket?.readyState === WebSocket.OPEN && captionRoomId === roomId) return;
  captionSocket?.close();
  captionRoomId = roomId;
  captionSocket = new WebSocket(`ws://127.0.0.1:8000/api/captions/auto/${roomId}`);
  const socket = captionSocket;
  socket.onmessage = (event) => {
    try {
      const message = JSON.parse(event.data);
      if (message.type === 'caption' && activeTabId) {
        letterBuffer = String(message.text || '');
        if (captionsVisible || letterBuffer) {
          captionsVisible = true;
          sendToOverlay(activeTabId, {
            type: 'SIGNBRIDGE_CAPTION',
            text: letterBuffer,
            status: 'Live caption from SignBridge',
          }).catch((error) => console.error('Could not show caption overlay', error));
        }
      } else if (message.type === 'invite' && activeTabId) {
        sendToOverlay(activeTabId, {
          type: 'SIGNBRIDGE_INVITE',
          language: message.language || 'English',
        }).catch((error) => console.error('Could not show caption invite', error));
      } else if (message.type === 'invite_sent' && pendingInviteResolve) {
        const resolve = pendingInviteResolve;
        pendingInviteResolve = null;
        resolve({ ok: true, peersNotified: Number(message.peers_notified || 0) });
      } else if (message.type === 'invite_accepted') {
        notifyPopup({
          type: 'CAPTION_RELAY_STATE',
          connected: true,
          message: 'Another participant enabled live English captions.',
        });
      }
    } catch (error) {
      console.error('Invalid shared caption', error);
    }
  };
  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Caption server did not respond. Is the SignBridge backend running?')), 5000);
    socket.addEventListener('open', () => { clearTimeout(timeout); resolve(); }, { once: true });
    socket.addEventListener('error', () => { clearTimeout(timeout); reject(new Error('Caption sharing needs the SignBridge server.')); }, { once: true });
    socket.addEventListener('close', () => { clearTimeout(timeout); reject(new Error('Caption server closed the connection.')); }, { once: true });
  });
  notifyPopup({ type: 'CAPTION_RELAY_STATE', connected: true, message: 'Connected to this call’s caption room.' });
}

function connectRecognitionSocket(mode) {
  recognitionMode = mode === 'alphabet' ? 'alphabet' : 'words';
  recognitionSocket?.close();
  const endpoint = recognitionMode === 'words'
    ? 'ws://127.0.0.1:8000/api/recognize/live-words'
    : 'ws://127.0.0.1:8000/api/recognize/live';
  const socket = new WebSocket(endpoint);
  recognitionSocket = socket;
  socket.binaryType = 'arraybuffer';

  return new Promise((resolve, reject) => {
    let settled = false;
    const timeout = setTimeout(() => {
      if (settled) return;
      settled = true;
      socket.close();
      reject(new Error('Recognition server did not respond. Is FastAPI running on port 8000?'));
    }, 5000);

    socket.onopen = () => {
      clearTimeout(timeout);
      isRunning = true;
      isPaused = false;
      captionsVisible = true;
      chrome.storage.local.set({
        signbridgeTargetLanguage: 'English',
        signbridgeSessionOpen: true,
        signbridgeRunning: true,
        signbridgeRecognitionMode: recognitionMode,
      });
      notifyPopup({
        type: 'RECOGNITION_STATE',
        running: true,
        mode: recognitionMode,
        message: recognitionMode === 'words' ? 'Connected · sign one of 590 trained words' : 'Connected · hold one A–Z sign in view',
      });
      const prompt = recognitionMode === 'words' ? 'Sign one ISL word' : 'Show an A–Z sign';
      const recognitionStatus = recognitionMode === 'words' ? 'SignBridge · recognizing ISL words' : 'SignBridge · recognizing letters';
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: letterBuffer || prompt,
        status: recognitionStatus,
      }).catch(() => {});
      if (captionSocket?.readyState === WebSocket.OPEN) {
        captionSocket.send(JSON.stringify({ type: 'caption', text: letterBuffer }));
      }
      if (!settled) {
        settled = true;
        resolve();
      }
    };

    socket.onmessage = (event) => {
      frameInFlight = false;
      try {
        const result = JSON.parse(event.data);
        if (recognitionMode === 'words' && !result.ready) return;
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
        const neededFrames = recognitionMode === 'words'
          ? (result.final ? 1 : 2)
          : (Number(result.confidence_margin) >= 1 ? 2 : 4);
        if (candidateFrames >= neededFrames && !lastLetter) {
          letterBuffer += recognitionMode === 'words'
            ? `${letterBuffer && !letterBuffer.endsWith(' ') ? ' ' : ''}${candidate}`
            : candidate;
          lastLetter = candidate;
          sendToOverlay(activeTabId, {
            type: 'SIGNBRIDGE_CAPTION',
            text: letterBuffer,
            status: currentCaptionStatus(),
          }).catch(() => {});
          notifyPopup({ type: 'CAPTION_TEXT', text: letterBuffer });
          if (captionSocket?.readyState === WebSocket.OPEN) {
            captionSocket.send(JSON.stringify({ type: 'caption', text: letterBuffer }));
          }
          if (result.final) {
            noHandFrames = 3;
            lastLetter = '';
          }
        }
      } catch (error) {
        console.error('Invalid recognizer response', error);
      }
    };

    socket.onerror = () => {
      clearTimeout(timeout);
      if (!settled) {
        settled = true;
        reject(new Error('Could not connect. Is FastAPI running on port 8000?'));
      }
      if (recognitionSocket === socket) {
        isRunning = false;
        chrome.storage.local.set({ signbridgeRunning: false });
        notifyPopup({ type: 'RECOGNITION_STATE', running: false, message: 'Could not connect. Is FastAPI running on port 8000?' });
      }
    };

    socket.onclose = () => {
      clearTimeout(timeout);
      if (!settled) {
        settled = true;
        reject(new Error('Recognition connection closed.'));
      }
      if (recognitionSocket === socket) {
        recognitionSocket = null;
        isRunning = false;
        chrome.storage.local.set({ signbridgeRunning: false });
        notifyPopup({ type: 'RECOGNITION_STATE', running: false, message: 'Recognition connection closed.' });
      }
    };
  });
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'GET_SIGNBRIDGE_STATE') {
    sendResponse({
      running: isRunning,
      paused: isPaused,
      mode: recognitionMode,
      captionText: letterBuffer,
    });
    return true;
  }

  if (message.type === 'JOIN_AUTO_CAPTIONS') {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
        await joinCallCaptions(tab, { showOverlay: message.showOverlay !== false });
        sendResponse({ ok: true });
      } catch (error) {
        sendResponse({ ok: false, error: error.message || 'Could not join captions.' });
      }
    })();
    return true;
  }

  if (message.type === 'INVITE_PARTICIPANT') {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
        await joinCallCaptions(tab, { showOverlay: false });
        const result = await new Promise((resolve) => {
          const timeout = setTimeout(() => {
            if (pendingInviteResolve) {
              pendingInviteResolve = null;
              resolve({ ok: true, peersNotified: 0 });
            }
          }, 3000);
          pendingInviteResolve = (payload) => {
            clearTimeout(timeout);
            resolve(payload);
          };
          captionSocket.send(JSON.stringify({ type: 'invite', language: 'English' }));
        });
        sendResponse(result);
      } catch (error) {
        sendResponse({ ok: false, error: error.message || 'Could not send invitation.' });
      }
    })();
    return true;
  }

  if (message.type === 'ACCEPT_CAPTION_INVITE') {
    captionsVisible = true;
    if (activeTabId) {
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: letterBuffer || 'Waiting for live captions…',
        status: 'Live English captions enabled',
      }).catch(() => {});
    }
    if (captionSocket?.readyState === WebSocket.OPEN) {
      captionSocket.send(JSON.stringify({ type: 'invite_accepted' }));
    }
    sendResponse({ ok: true });
    return true;
  }

  if (message.type === 'DECLINE_CAPTION_INVITE') {
    captionsVisible = false;
    sendResponse({ ok: true });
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
        isPaused = false;
        await joinCallCaptions(tab, { showOverlay: true });
        await ensureOffscreen();
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: activeTabId });
        await chrome.runtime.sendMessage({ type: 'OFFSCREEN_START', streamId });
        await connectRecognitionSocket(message.mode);
        sendResponse({ ok: true });
      } catch (error) {
        isRunning = false;
        chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' }).catch(() => {});
        chrome.storage.local.set({ signbridgeRunning: false });
        sendResponse({ ok: false, error: error.message || 'Could not start recognition.' });
      }
    })();
    return true;
  }

  if (message.type === 'SWITCH_RECOGNITION_MODE') {
    (async () => {
      try {
        candidate = '';
        candidateFrames = 0;
        lastLetter = '';
        noHandFrames = 0;
        frameInFlight = false;
        if (isRunning && activeTabId) {
          await connectRecognitionSocket(message.mode);
        } else {
          recognitionMode = message.mode === 'alphabet' ? 'alphabet' : 'words';
          await chrome.storage.local.set({ signbridgeRecognitionMode: recognitionMode });
        }
        sendResponse({ ok: true, mode: recognitionMode });
      } catch (error) {
        sendResponse({ ok: false, error: error.message || 'Could not switch mode.' });
      }
    })();
    return true;
  }

  if (message.type === 'OFFSCREEN_FRAME' && recognitionSocket?.readyState === WebSocket.OPEN) {
    if (!frameInFlight && !isPaused) {
      const bytes = Uint8Array.from(atob(message.frame), (char) => char.charCodeAt(0));
      frameInFlight = true;
      recognitionSocket.send(bytes);
    }
    sendResponse({ accepted: true });
    return true;
  }

  if (message.type === 'PAUSE_SIGNBRIDGE') {
    isPaused = !isPaused;
    if (activeTabId) {
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: letterBuffer || (recognitionMode === 'words' ? 'Sign one ISL word' : 'Show an A–Z sign'),
        status: currentCaptionStatus(),
      }).catch(() => {});
    }
    sendResponse({ ok: true, paused: isPaused });
    return true;
  }

  if (message.type === 'STOP_SIGNBRIDGE') {
    const closingRecognition = recognitionSocket;
    recognitionSocket = null;
    closingRecognition?.close();
    captionSocket?.close();
    captionSocket = null;
    captionRoomId = '';
    isRunning = false;
    isPaused = false;
    captionsVisible = false;
    chrome.runtime.sendMessage({ type: 'OFFSCREEN_STOP' }).catch(() => {});
    if (activeTabId) {
      chrome.tabs.sendMessage(activeTabId, { type: 'SIGNBRIDGE_REMOVE' }).catch(() => {});
    }
    chrome.storage.local.set({ signbridgeRunning: false });
    notifyPopup({ type: 'RECOGNITION_STATE', running: false, message: 'Recognition stopped.' });
    return true;
  }

  if (message.type === 'APPEND_SPACE') {
    letterBuffer += ' ';
    if (activeTabId) {
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: letterBuffer,
        status: currentCaptionStatus(),
      }).catch(() => {});
    }
    if (captionSocket?.readyState === WebSocket.OPEN) {
      captionSocket.send(JSON.stringify({ type: 'caption', text: letterBuffer }));
    }
    return true;
  }

  if (message.type === 'CLEAR_CAPTION') {
    letterBuffer = '';
    if (activeTabId) {
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: '',
        status: currentCaptionStatus(),
      }).catch(() => {});
    }
    if (captionSocket?.readyState === WebSocket.OPEN) {
      captionSocket.send(JSON.stringify({ type: 'caption', text: '' }));
    }
    return true;
  }
});
