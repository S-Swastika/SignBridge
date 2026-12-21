const setupView = document.querySelector('#setup-view');
const liveView = document.querySelector('#live-view');
const askButton = document.querySelector('#ask-button');
const choiceWaiting = document.querySelector('#choice-waiting');
const languageOptions = document.querySelector('#language-options');
const startButton = document.querySelector('#start-button');
const targetLanguageLabel = document.querySelector('#target-language-label');
const captureButton = document.querySelector('#capture-button');
const captureStatus = document.querySelector('#capture-status');
const caption = document.querySelector('#translation-caption');
const pauseButton = document.querySelector('#pause-button');
const endButton = document.querySelector('#end-button');
const backButton = document.querySelector('#back-button');
const spaceButton = document.querySelector('#space-button');
const clearButton = document.querySelector('#clear-button');
let selectedLanguage = '';
let isRunning = false;

function status(message, error = false) { captureStatus.textContent = message; captureStatus.classList.toggle('is-error', error); }
function showLive(language) { selectedLanguage = language; targetLanguageLabel.textContent = language; setupView.classList.add('hidden'); liveView.classList.remove('hidden'); }
function showSetup() { liveView.classList.add('hidden'); setupView.classList.remove('hidden'); }
askButton.addEventListener('click', () => { choiceWaiting.classList.add('hidden'); languageOptions.classList.remove('hidden'); askButton.innerHTML = '<span aria-hidden="true">↗</span> Choose the participant language'; askButton.disabled = true; });
languageOptions.addEventListener('click', (event) => { const choice = event.target.closest('[data-language]'); if (!choice) return; selectedLanguage = choice.dataset.language; languageOptions.querySelectorAll('[data-language]').forEach((button) => { button.classList.toggle('selected', button === choice); button.setAttribute('aria-pressed', String(button === choice)); }); askButton.innerHTML = `<span aria-hidden="true">✓</span> Selected: ${selectedLanguage}`; startButton.disabled = false; });
startButton.addEventListener('click', async () => {
  if (!selectedLanguage) return;
  await chrome.storage.local.set({ signbridgeTargetLanguage: selectedLanguage, signbridgeSessionOpen: true, signbridgeRunning: false });
  showLive(selectedLanguage);
  status('Joining this call’s automatic caption stream…');
  const result = await chrome.runtime.sendMessage({ type: 'JOIN_AUTO_CAPTIONS' });
  status(result?.ok ? 'Connected. Captions from another SignBridge participant will appear over the call.' : (result?.error || 'Could not join this call’s captions.'), !result?.ok);
});
captureButton.addEventListener('click', async () => {
  if (isRunning) { chrome.runtime.sendMessage({ type: 'STOP_SIGNBRIDGE' }); isRunning = false; setCaptureButton(false); status('Recognition stopped.'); return; }
  captureButton.disabled = true; captureButton.textContent = 'Connecting…';
  const result = await chrome.runtime.sendMessage({ type: 'START_SIGNBRIDGE' });
  if (!result?.ok) { setCaptureButton(false); status(result?.error || 'Could not start recognition.', true); return; }
  isRunning = true; setCaptureButton(true); status('Connected. Captions are overlaid on the call tab.');
  await chrome.storage.local.set({ signbridgeRunning: true });
});
function setCaptureButton(running) { captureButton.disabled = false; captureButton.textContent = running ? 'Stop live recognition' : 'Start live recognition'; captureButton.classList.toggle('is-running', running); }
pauseButton.addEventListener('click', () => { chrome.runtime.sendMessage({ type: 'PAUSE_SIGNBRIDGE' }); pauseButton.textContent = pauseButton.textContent.includes('Pause') ? 'Resume translation' : 'Ⅱ Pause translation'; });
spaceButton.addEventListener('click', () => chrome.runtime.sendMessage({ type: 'APPEND_SPACE' }));
clearButton.addEventListener('click', () => chrome.runtime.sendMessage({ type: 'CLEAR_CAPTION' }));
async function endSession() { chrome.runtime.sendMessage({ type: 'STOP_SIGNBRIDGE' }); await chrome.storage.local.remove(['signbridgeTargetLanguage','signbridgeSessionOpen','signbridgeRunning']); isRunning = false; selectedLanguage = ''; startButton.disabled = true; setCaptureButton(false); choiceWaiting.classList.remove('hidden'); languageOptions.classList.add('hidden'); askButton.disabled = false; askButton.innerHTML = '<span aria-hidden="true">↗</span> Ask participant to choose'; caption.textContent = 'Your recognized A–Z letters will appear here.'; showSetup(); }
endButton.addEventListener('click', endSession); backButton.addEventListener('click', endSession);
chrome.runtime.onMessage.addListener((message) => { if (message.type === 'RECOGNITION_STATE') { status(message.message, !message.running && /could not|failed|closed/i.test(message.message)); if (message.running !== undefined) { isRunning = message.running; setCaptureButton(isRunning); } } });
chrome.storage.local.get(['signbridgeTargetLanguage','signbridgeSessionOpen','signbridgeRunning']).then((state) => { if (state.signbridgeSessionOpen && state.signbridgeTargetLanguage) { showLive(state.signbridgeTargetLanguage); isRunning = Boolean(state.signbridgeRunning); setCaptureButton(isRunning); status(isRunning ? 'Live captions are running over the call tab.' : 'Ready. Start live recognition; captions will appear over the call tab.'); } });
