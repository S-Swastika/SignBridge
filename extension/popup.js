const API_URL = 'http://127.0.0.1:8000';

const setupView = document.querySelector('#setup-view');
const liveView = document.querySelector('#live-view');
const askButton = document.querySelector('#ask-button');
const liveAskButton = document.querySelector('#live-ask-button');
const inviteStatus = document.querySelector('#invite-status');
const createRoomButton = document.querySelector('#create-room-button');
const createdRoomBanner = document.querySelector('#created-room-banner');
const createdRoomCode = document.querySelector('#created-room-code');
const roomCodeInput = document.querySelector('#room-code-input');
const joinRoomButton = document.querySelector('#join-room-button');
const startButton = document.querySelector('#start-button');
const setupStatus = document.querySelector('#setup-status');
const targetLanguageLabel = document.querySelector('#target-language-label');
const liveRoomPill = document.querySelector('#live-room-pill');
const captureButton = document.querySelector('#capture-button');
const recognitionMode = document.querySelector('#recognition-mode');
const liveRecognitionMode = document.querySelector('#live-recognition-mode');
const captureStatus = document.querySelector('#capture-status');
const caption = document.querySelector('#translation-caption');
const captionKicker = document.querySelector('#caption-kicker');
const pauseButton = document.querySelector('#pause-button');
const endButton = document.querySelector('#end-button');
const backButton = document.querySelector('#back-button');
const spaceButton = document.querySelector('#space-button');
const clearButton = document.querySelector('#clear-button');

const DEFAULT_INVITE_NOTE =
  'Local prototype: no published extension install link is available yet. Participants without the unpacked extension will not see an automatic prompt, and you can start translation right away.';
let isRunning = false;
let isPaused = false;

function status(message, error = false) {
  captureStatus.textContent = message;
  captureStatus.classList.toggle('is-error', error);
}

function setSetupStatus(message = '', error = false) {
  setupStatus.textContent = message;
  setupStatus.classList.toggle('hidden', !message);
  setupStatus.classList.toggle('is-error', error);
}

function setInviteNote(message, error = false) {
  inviteStatus.textContent = message;
  inviteStatus.classList.toggle('is-error', error);
}

function normalizedRoomCode() {
  return roomCodeInput.value.trim().toUpperCase().replace(/[^A-Z0-9_-]/g, '');
}

function activeMode() {
  return liveView.classList.contains('hidden') ? recognitionMode.value : liveRecognitionMode.value;
}

function syncModeSelectors(modeValue) {
  const normalized = modeValue === 'alphabet' ? 'alphabet' : 'words';
  recognitionMode.value = normalized;
  liveRecognitionMode.value = normalized;
  const words = normalized === 'words';
  captionKicker.textContent = words ? 'RECOGNIZED ISL WORDS' : 'RECOGNIZED ISL LETTERS';
  if (!caption.classList.contains('has-letters')) {
    caption.textContent = words ? 'Your recognized ISL words will appear here.' : 'Your recognized A–Z letters will appear here.';
  }
}

function showLive(roomCode = '') {
  targetLanguageLabel.textContent = 'English';
  liveRoomPill.textContent = roomCode ? `Room: ${roomCode}` : 'Auto URL room';
  setupView.classList.add('hidden');
  liveView.classList.remove('hidden');
}

function showSetup() {
  liveView.classList.add('hidden');
  setupView.classList.remove('hidden');
}

function setCaptureButton(running) {
  captureButton.disabled = false;
  captureButton.textContent = running ? 'Stop live recognition' : 'Start live recognition';
  captureButton.classList.toggle('is-running', running);
}

function setPauseButton(paused) {
  isPaused = Boolean(paused);
  pauseButton.textContent = isPaused ? 'Resume translation' : 'Ⅱ Pause translation';
}

async function ensureCameraPermission() {
  if (!navigator.mediaDevices?.getUserMedia) return 'tab';
  try {
    const tempStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: 'user' },
    });
    tempStream.getTracks().forEach((track) => track.stop());
    return 'camera';
  } catch {
    return 'tab';
  }
}

async function createRoomCode() {
  createRoomButton.disabled = true;
  setSetupStatus('');
  try {
    const resp = await fetch(`${API_URL}/api/calls`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ label: 'Browser call' }),
    });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || 'Could not create room code.');
    const code = String(body.room_code || '').toUpperCase();
    roomCodeInput.value = code;
    createdRoomCode.textContent = code;
    createdRoomBanner.classList.remove('hidden');
    await chrome.storage.local.set({ signbridgeRoomCode: code });
    const joined = await chrome.runtime.sendMessage({ type: 'JOIN_CALL_ROOM', roomCode: code, showOverlay: false });
    if (!joined?.ok) setSetupStatus(joined?.error || 'Could not connect to created room.', true);
  } catch (error) {
    setSetupStatus(error?.message || 'Could not reach SignBridge backend.', true);
  } finally {
    createRoomButton.disabled = false;
  }
}

async function joinRoomCode() {
  const code = normalizedRoomCode();
  roomCodeInput.value = code;
  setSetupStatus('');
  await chrome.storage.local.set({ signbridgeRoomCode: code });
  const result = await chrome.runtime.sendMessage({
    type: 'JOIN_CALL_ROOM',
    roomCode: code,
    showOverlay: true,
  });
  if (!result?.ok) {
    setSetupStatus(result?.error || 'Could not join call room.', true);
    return;
  }
  setInviteNote(
    code
      ? `Joined room ${code}. Captions from SignBridge users in this room will appear over the call.`
      : 'Connected to this call URL room.',
    false,
  );
}

async function inviteOtherParticipant(triggerButton) {
  const originalLabel = triggerButton.innerHTML;
  triggerButton.disabled = true;
  triggerButton.textContent = 'Sending invite…';
  try {
    const code = normalizedRoomCode();
    const result = await chrome.runtime.sendMessage({ type: 'INVITE_PARTICIPANT', roomCode: code });
    if (!result?.ok) {
      const errorMessage = result?.error || 'Could not reach the SignBridge call server.';
      if (liveView.classList.contains('hidden')) {
        setInviteNote(`${errorMessage} You can still start translation once the backend is running.`, true);
      } else {
        status(errorMessage, true);
      }
      return;
    }
    const peers = Number(result.peersNotified || 0);
    const message = peers > 0
      ? `Invitation sent to ${peers} active SignBridge participant${peers === 1 ? '' : 's'} in this call room.`
      : 'No active SignBridge extension was detected in this call room yet. Local prototype: participants need the unpacked extension active on their call tab (and matching room code if used) to receive a prompt. You can start translation right away.';
    if (liveView.classList.contains('hidden')) {
      setInviteNote(message, false);
    } else {
      status(message, false);
    }
  } finally {
    triggerButton.disabled = false;
    triggerButton.innerHTML = originalLabel;
  }
}

createRoomButton.addEventListener('click', createRoomCode);
joinRoomButton.addEventListener('click', joinRoomCode);
askButton.addEventListener('click', () => inviteOtherParticipant(askButton));
liveAskButton.addEventListener('click', () => inviteOtherParticipant(liveAskButton));

startButton.addEventListener('click', async () => {
  const mode = recognitionMode.value;
  const code = normalizedRoomCode();
  setSetupStatus('');
  startButton.disabled = true;
  startButton.textContent = 'Starting…';
  const captureSource = await ensureCameraPermission();
  await chrome.storage.local.set({
    signbridgeTargetLanguage: 'English',
    signbridgeSessionOpen: true,
    signbridgeRecognitionMode: mode,
    signbridgeRoomCode: code,
  });
  const result = await chrome.runtime.sendMessage({
    type: 'START_SIGNBRIDGE',
    mode,
    roomCode: code,
    captureSource,
  });
  if (!result?.ok) {
    startButton.disabled = false;
    startButton.innerHTML = 'Start translation <span aria-hidden="true">→</span>';
    setSetupStatus(result?.error || 'Could not start recognition.', true);
    return;
  }
  window.close();
});

captureButton.addEventListener('click', async () => {
  if (isRunning) {
    chrome.runtime.sendMessage({ type: 'STOP_SIGNBRIDGE' });
    isRunning = false;
    setCaptureButton(false);
    setPauseButton(false);
    status('Recognition stopped.');
    return;
  }
  captureButton.disabled = true;
  captureButton.textContent = 'Connecting…';
  const captureSource = await ensureCameraPermission();
  const code = normalizedRoomCode();
  const result = await chrome.runtime.sendMessage({
    type: 'START_SIGNBRIDGE',
    mode: liveRecognitionMode.value,
    roomCode: code,
    captureSource,
  });
  if (!result?.ok) {
    setCaptureButton(false);
    status(result?.error || 'Could not start recognition.', true);
    return;
  }
  window.close();
});

async function handleModeChange(nextMode) {
  syncModeSelectors(nextMode);
  await chrome.storage.local.set({ signbridgeRecognitionMode: nextMode });
  if (isRunning) {
    const result = await chrome.runtime.sendMessage({ type: 'SWITCH_RECOGNITION_MODE', mode: nextMode });
    if (!result?.ok) {
      status(result?.error || 'Could not switch recognition mode.', true);
    }
  }
}

recognitionMode.addEventListener('change', () => handleModeChange(recognitionMode.value));
liveRecognitionMode.addEventListener('change', () => handleModeChange(liveRecognitionMode.value));

pauseButton.addEventListener('click', async () => {
  const result = await chrome.runtime.sendMessage({ type: 'PAUSE_SIGNBRIDGE' });
  setPauseButton(result?.paused);
  status(result?.paused ? 'Recognition paused.' : 'Recognition resumed.');
});

spaceButton.addEventListener('click', () => chrome.runtime.sendMessage({ type: 'APPEND_SPACE' }));
clearButton.addEventListener('click', () => {
  chrome.runtime.sendMessage({ type: 'CLEAR_CAPTION' });
  caption.classList.remove('has-letters');
  syncModeSelectors(activeMode());
});

async function endSession() {
  chrome.runtime.sendMessage({ type: 'STOP_SIGNBRIDGE' });
  await chrome.storage.local.remove(['signbridgeTargetLanguage', 'signbridgeSessionOpen', 'signbridgeRunning']);
  isRunning = false;
  setCaptureButton(false);
  setPauseButton(false);
  caption.classList.remove('has-letters');
  setSetupStatus('');
  setInviteNote(DEFAULT_INVITE_NOTE, false);
  syncModeSelectors(recognitionMode.value);
  showSetup();
}

endButton.addEventListener('click', endSession);
backButton.addEventListener('click', endSession);

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === 'RECOGNITION_STATE') {
    status(message.message, !message.running && /could not|failed|closed/i.test(message.message));
    if (message.running !== undefined) {
      isRunning = message.running;
      setCaptureButton(isRunning);
    }
  }
  if (message.type === 'CAPTION_TEXT') {
    if (message.text) {
      caption.textContent = message.text;
      caption.classList.add('has-letters');
    } else {
      caption.classList.remove('has-letters');
      syncModeSelectors(activeMode());
    }
  }
});

async function initPopup() {
  const storageState = await chrome.storage.local.get([
    'signbridgeSessionOpen',
    'signbridgeRunning',
    'signbridgeRecognitionMode',
    'signbridgeRoomCode',
  ]);
  let runtimeState = null;
  try {
    runtimeState = await chrome.runtime.sendMessage({ type: 'GET_SIGNBRIDGE_STATE' });
  } catch {
    runtimeState = null;
  }

  const mode = runtimeState?.mode || storageState.signbridgeRecognitionMode || 'words';
  syncModeSelectors(mode);

  const roomCode = runtimeState?.roomCode || storageState.signbridgeRoomCode || '';
  if (roomCode) {
    roomCodeInput.value = roomCode;
    createdRoomCode.textContent = roomCode;
  }

  const running = Boolean(runtimeState?.running ?? storageState.signbridgeRunning);
  if (running || storageState.signbridgeSessionOpen) {
    showLive(roomCode);
    isRunning = running;
    setCaptureButton(isRunning);
    setPauseButton(Boolean(runtimeState?.paused));
    if (runtimeState?.captionText) {
      caption.textContent = runtimeState.captionText;
      caption.classList.add('has-letters');
    }
    const sourceLabel = runtimeState?.captureSource === 'camera' ? 'camera landmarks' : 'call capture';
    status(
      isRunning
        ? `Live English captions are running (${sourceLabel}).`
        : 'Ready. Start live recognition; captions will appear over the call tab.',
    );
  } else {
    showSetup();
    chrome.runtime.sendMessage({ type: 'JOIN_CALL_ROOM', roomCode, showOverlay: false }).catch(() => {});
  }
}

initPopup();
