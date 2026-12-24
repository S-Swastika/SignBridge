let activeTabId = null;
let recognitionSocket = null;
let callSocket = null;
let pingTimer = null;
let letterBuffer = '';
let finalizedSentences = [];
let currentInterimText = '';
let activeUtteranceId = '';
let candidate = '';
let candidateFrames = 0;
let lastLetter = '';
let noHandFrames = 0;
let frameInFlight = false;
let currentRoomId = '';
let currentRoomCode = '';
let recognitionMode = 'words';
let captureSource = 'camera';
let isRunning = false;
let isPaused = false;
let captionsVisible = false;
let pendingInviteResolve = null;

function notifyPopup(payload) {
  chrome.runtime.sendMessage(payload).catch(() => {});
}

async function callUrlRoomId(callUrl) {
  const url = new URL(callUrl);
  const normalized = `${url.origin}${url.pathname.replace(/\/$/, '')}`;
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(normalized));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function resolveRoomKey(tab, explicitRoomCode = '') {
  const cleaned = String(explicitRoomCode || '').trim().toUpperCase().replace(/[^A-Z0-9_-]/g, '');
  if (cleaned.length >= 4) {
    currentRoomCode = cleaned;
    return cleaned.toLowerCase();
  }
  currentRoomCode = '';
  if (!tab?.url || !/^https?:/.test(tab.url)) {
    throw new Error('Open your video call first (or enter a room code), then enable SignBridge.');
  }
  return callUrlRoomId(tab.url);
}

async function ensureOffscreen() {
  const contexts = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  if (!contexts.length) {
    await chrome.offscreen.createDocument({
      url: 'offscreen.html',
      reasons: ['USER_MEDIA'],
      justification: 'Extract local hand landmarks from signer video for live sign recognition.',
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
  await chrome.tabs.sendMessage(tabId, { type: 'SIGNBRIDGE_CAPTION', text: displayCaptionText(), status });
}

function displayCaptionText() {
  if (recognitionMode === 'alphabet') return letterBuffer;
  const parts = [...finalizedSentences.slice(-1), currentInterimText].filter(Boolean);
  return parts.join(' · ') || letterBuffer;
}

function currentCaptionStatus() {
  if (isPaused) return 'SignBridge · paused';
  const sourceTag = captureSource === 'camera' ? 'camera landmarks' : 'tab capture';
  return recognitionMode === 'words'
    ? `Live ISL word caption · 590-word (${sourceTag})`
    : `Live ISL alphabet caption (${sourceTag})`;
}

function stopPingLoop() {
  if (pingTimer) clearInterval(pingTimer);
  pingTimer = null;
}

async function joinCallRoom(tab, { roomCode = '', showOverlay = true } = {}) {
  const roomKey = await resolveRoomKey(tab, roomCode);
  if (tab?.id && tab.url && /^https?:/.test(tab.url)) {
    activeTabId = tab.id;
  }
  if (showOverlay && activeTabId) {
    captionsVisible = true;
    await showCaptionOverlay(activeTabId);
  }
  if (callSocket?.readyState === WebSocket.OPEN && currentRoomId === roomKey) return;
  stopPingLoop();
  callSocket?.close();
  currentRoomId = roomKey;
  callSocket = new WebSocket(`ws://127.0.0.1:8000/api/calls/${roomKey}`);
  const socket = callSocket;

  socket.onmessage = (event) => {
    try {
      const message = JSON.parse(event.data);
      if (message.type === 'pong') return;
      if ((message.type === 'caption_interim' || message.type === 'caption_final') && activeTabId) {
        const text = String(message.english_text || message.text || '');
        if (text || captionsVisible) {
          captionsVisible = true;
          sendToOverlay(activeTabId, {
            type: 'SIGNBRIDGE_CAPTION',
            text,
            status: message.is_final ? 'Live caption from SignBridge' : 'SignBridge · signing…',
          }).catch(() => {});
        }
      } else if (message.type === 'avatar_sequence' && activeTabId) {
        captionsVisible = true;
        sendToOverlay(activeTabId, {
          type: 'SIGNBRIDGE_AVATAR',
          text: message.text || '',
          isl_glosses: message.isl_glosses || [],
        }).catch(() => {});
      } else if (message.type === 'invite' && activeTabId) {
        sendToOverlay(activeTabId, {
          type: 'SIGNBRIDGE_INVITE',
          language: message.language || 'English',
        }).catch(() => {});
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
      console.error('Invalid call socket message', error);
    }
  };

  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Call server did not respond. Is the SignBridge backend running?')), 5000);
    socket.addEventListener('open', () => {
      clearTimeout(timeout);
      socket.send(JSON.stringify({ type: 'join', role: 'signer', target_language: 'English' }));
      stopPingLoop();
      pingTimer = setInterval(() => {
        if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'ping' }));
      }, 25000);
      resolve();
    }, { once: true });
    socket.addEventListener('error', () => { clearTimeout(timeout); reject(new Error('Call sharing needs the SignBridge server.')); }, { once: true });
    socket.addEventListener('close', () => { clearTimeout(timeout); stopPingLoop(); reject(new Error('Call server closed the connection.')); }, { once: true });
  });
  notifyPopup({ type: 'CAPTION_RELAY_STATE', connected: true, message: 'Connected to this call room.' });
}

function sendCallCaption({ isFinal, tokens, text, utteranceId }) {
  if (callSocket?.readyState !== WebSocket.OPEN) return;
  callSocket.send(JSON.stringify({
    type: isFinal ? 'caption_final' : 'caption_interim',
    utterance_id: utteranceId || '',
    tokens: tokens || [],
    text: text || '',
  }));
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
      const recognitionStatus = recognitionMode === 'words'
        ? `SignBridge · recognizing ISL words (${captureSource})`
        : `SignBridge · recognizing letters (${captureSource})`;
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: displayCaptionText() || prompt,
        status: recognitionStatus,
      }).catch(() => {});
      if (!settled) {
        settled = true;
        resolve();
      }
    };

    socket.onmessage = (event) => {
      frameInFlight = false;
      try {
        const result = JSON.parse(event.data);
        if (recognitionMode === 'words') {
          if (result.utterance_final && result.utterance_text) {
            const finalText = String(result.english_text || result.utterance_text);
            if (!finalizedSentences.length || finalizedSentences[finalizedSentences.length - 1] !== finalText) {
              finalizedSentences.push(finalText);
              if (finalizedSentences.length > 3) finalizedSentences = finalizedSentences.slice(-3);
            }
            currentInterimText = '';
            letterBuffer = displayCaptionText();
            sendToOverlay(activeTabId, {
              type: 'SIGNBRIDGE_CAPTION',
              text: letterBuffer,
              status: currentCaptionStatus(),
            }).catch(() => {});
            notifyPopup({ type: 'CAPTION_TEXT', text: letterBuffer });
            sendCallCaption({
              isFinal: true,
              tokens: result.utterance_tokens || [],
              text: finalText,
              utteranceId: result.utterance_id,
            });
            noHandFrames = 3;
            lastLetter = '';
            return;
          }
          if (!result.ready) return;
        }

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
          if (recognitionMode === 'words') {
            if (result.utterance_text) {
              currentInterimText = String(result.english_text || result.utterance_text);
              activeUtteranceId = String(result.utterance_id || '');
            } else {
              currentInterimText = currentInterimText ? `${currentInterimText} ${candidate}` : candidate;
            }
            letterBuffer = displayCaptionText();
            sendCallCaption({
              isFinal: false,
              tokens: result.utterance_tokens || [candidate],
              text: currentInterimText,
              utteranceId: activeUtteranceId,
            });
          } else {
            letterBuffer += candidate;
            sendCallCaption({ isFinal: false, tokens: [], text: letterBuffer, utteranceId: '' });
          }
          lastLetter = candidate;
          sendToOverlay(activeTabId, {
            type: 'SIGNBRIDGE_CAPTION',
            text: letterBuffer,
            status: currentCaptionStatus(),
          }).catch(() => {});
          notifyPopup({ type: 'CAPTION_TEXT', text: letterBuffer });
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

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === 'GET_SIGNBRIDGE_STATE') {
    sendResponse({
      running: isRunning,
      paused: isPaused,
      mode: recognitionMode,
      roomCode: currentRoomCode,
      captureSource,
      captionText: displayCaptionText(),
    });
    return true;
  }

  if (message.type === 'JOIN_CALL_ROOM' || message.type === 'JOIN_AUTO_CAPTIONS') {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
        await joinCallRoom(tab, {
          roomCode: message.roomCode || '',
          showOverlay: message.showOverlay !== false,
        });
        sendResponse({ ok: true, roomCode: currentRoomCode });
      } catch (error) {
        sendResponse({ ok: false, error: error.message || 'Could not join call room.' });
      }
    })();
    return true;
  }

  if (message.type === 'INVITE_PARTICIPANT') {
    (async () => {
      try {
        const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
        await joinCallRoom(tab, { roomCode: message.roomCode || '', showOverlay: false });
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
          callSocket.send(JSON.stringify({ type: 'invite', language: 'English' }));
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
        text: displayCaptionText() || 'Waiting for live captions…',
        status: 'Live English captions enabled',
      }).catch(() => {});
    }
    if (callSocket?.readyState === WebSocket.OPEN) {
      callSocket.send(JSON.stringify({ type: 'invite_accepted' }));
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
        finalizedSentences = [];
        currentInterimText = '';
        activeUtteranceId = '';
        candidate = '';
        candidateFrames = 0;
        lastLetter = '';
        noHandFrames = 0;
        frameInFlight = false;
        isPaused = false;
        await joinCallRoom(tab, { roomCode: message.roomCode || '', showOverlay: true });
        await ensureOffscreen();

        let fallbackStreamId = '';
        try {
          fallbackStreamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: activeTabId });
        } catch {
          fallbackStreamId = '';
        }

        const startResult = await chrome.runtime.sendMessage({
          type: 'OFFSCREEN_START',
          source: message.captureSource || 'camera',
          streamId: fallbackStreamId,
        });
        if (!startResult?.ok) {
          throw new Error(startResult?.error || 'Could not start signer camera or call capture.');
        }
        captureSource = startResult.activeSource || 'camera';
        await connectRecognitionSocket(message.mode);
        sendResponse({ ok: true, captureSource, usingLandmarks: Boolean(startResult.usingLandmarks) });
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

  if (message.type === 'OFFSCREEN_LANDMARK_FRAME' && recognitionSocket?.readyState === WebSocket.OPEN) {
    if (!frameInFlight && !isPaused) {
      frameInFlight = true;
      recognitionSocket.send(JSON.stringify({
        type: 'landmark_frame',
        vector: message.vector ?? null,
        detected_hands: Number(message.detectedHands || 0),
      }));
    }
    sendResponse({ accepted: true });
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
        text: displayCaptionText() || (recognitionMode === 'words' ? 'Sign one ISL word' : 'Show an A–Z sign'),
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
    stopPingLoop();
    callSocket?.close();
    callSocket = null;
    currentRoomId = '';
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
    if (currentInterimText) currentInterimText += ' ';
    if (activeTabId) {
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: displayCaptionText(),
        status: currentCaptionStatus(),
      }).catch(() => {});
    }
    sendCallCaption({ isFinal: false, tokens: [], text: displayCaptionText(), utteranceId: activeUtteranceId });
    return true;
  }

  if (message.type === 'CLEAR_CAPTION') {
    letterBuffer = '';
    finalizedSentences = [];
    currentInterimText = '';
    if (recognitionSocket?.readyState === WebSocket.OPEN && recognitionMode === 'words') {
      recognitionSocket.send(JSON.stringify({ type: 'reset' }));
    }
    if (activeTabId) {
      sendToOverlay(activeTabId, {
        type: 'SIGNBRIDGE_CAPTION',
        text: '',
        status: currentCaptionStatus(),
      }).catch(() => {});
    }
    sendCallCaption({ isFinal: true, tokens: [], text: '', utteranceId: '' });
    return true;
  }
});
