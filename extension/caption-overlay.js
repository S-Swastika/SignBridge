(() => {
  if (window.__signbridgeCaptionInstalled) return;
  window.__signbridgeCaptionInstalled = true;
  const root = document.createElement('div');
  root.id = 'signbridge-caption-overlay';
  root.innerHTML =
    '<div class="sb-caption-brand"><span class="sb-caption-dot"></span> SignBridge <span class="sb-caption-status">Live ISL caption</span></div>' +
    '<div class="sb-caption-text" aria-live="polite"></div>' +
    '<div class="sb-avatar-cue" hidden></div>' +
    '<div class="sb-invite-actions" hidden>' +
      '<button type="button" class="sb-invite-accept">Enable captions</button>' +
      '<button type="button" class="sb-invite-dismiss">Dismiss</button>' +
    '</div>';
  const style = document.createElement('style');
  style.textContent =
    '#signbridge-caption-overlay{position:fixed;z-index:2147483647;left:50%;bottom:92px;transform:translateX(-50%);min-width:280px;max-width:min(80vw,680px);padding:11px 17px 13px;border:1px solid #b8d8ce;border-radius:14px;background:rgba(250,255,252,.96);box-shadow:0 8px 28px #071c1850;color:#17352e;font:600 22px/1.35 system-ui,sans-serif;text-align:center;pointer-events:none;backdrop-filter:blur(12px)}' +
    '#signbridge-caption-overlay.is-invite{pointer-events:auto;font-size:15px}' +
    '#signbridge-caption-overlay .sb-caption-brand{display:flex;align-items:center;justify-content:center;gap:7px;margin-bottom:5px;color:#71847c;font-size:10px;font-weight:700;letter-spacing:.07em;text-transform:uppercase}' +
    '#signbridge-caption-overlay .sb-caption-dot{width:7px;height:7px;border-radius:50%;background:#36a981}' +
    '#signbridge-caption-overlay .sb-caption-status{font-weight:500;letter-spacing:0;text-transform:none}' +
    '#signbridge-caption-overlay .sb-caption-text{min-height:1.35em}' +
    '#signbridge-caption-overlay .sb-avatar-cue{margin-top:6px;padding:6px 10px;border-radius:8px;background:#e8f5f0;color:#0a6b5e;font-size:13px;font-weight:600}' +
    '#signbridge-caption-overlay .sb-avatar-cue[hidden]{display:none}' +
    '#signbridge-caption-overlay .sb-invite-actions{display:flex;justify-content:center;gap:8px;margin-top:10px}' +
    '#signbridge-caption-overlay .sb-invite-actions[hidden]{display:none}' +
    '#signbridge-caption-overlay .sb-invite-accept,#signbridge-caption-overlay .sb-invite-dismiss{padding:7px 12px;border-radius:8px;font:700 12px/1 system-ui,sans-serif;cursor:pointer}' +
    '#signbridge-caption-overlay .sb-invite-accept{border:0;color:#fff;background:#087f70}' +
    '#signbridge-caption-overlay .sb-invite-dismiss{border:1px solid #cfe0d9;color:#4e655b;background:#fff}';
  document.documentElement.append(style, root);

  const textEl = root.querySelector('.sb-caption-text');
  const statusEl = root.querySelector('.sb-caption-status');
  const avatarCueEl = root.querySelector('.sb-avatar-cue');
  const inviteActions = root.querySelector('.sb-invite-actions');
  const acceptButton = root.querySelector('.sb-invite-accept');
  const dismissButton = root.querySelector('.sb-invite-dismiss');

  acceptButton.addEventListener('click', () => {
    root.classList.remove('is-invite');
    inviteActions.hidden = true;
    statusEl.textContent = 'Live English captions enabled';
    textEl.textContent = 'Waiting for live captions…';
    chrome.runtime.sendMessage({ type: 'ACCEPT_CAPTION_INVITE' });
  });

  dismissButton.addEventListener('click', () => {
    chrome.runtime.sendMessage({ type: 'DECLINE_CAPTION_INVITE' });
    root.remove();
    style.remove();
    window.__signbridgeCaptionInstalled = false;
  });

  chrome.runtime.onMessage.addListener((message) => {
    if (message.type === 'SIGNBRIDGE_CAPTION') {
      root.classList.remove('is-invite');
      inviteActions.hidden = true;
      textEl.textContent = message.text || 'Show a sign';
      statusEl.textContent = message.status || 'Live ISL caption';
    }
    if (message.type === 'SIGNBRIDGE_AVATAR') {
      const glosses = Array.isArray(message.isl_glosses) ? message.isl_glosses : [];
      if (glosses.length) {
        avatarCueEl.hidden = false;
        avatarCueEl.textContent = `Speaker → ISL signs: ${glosses.join(' · ')}`;
      } else if (message.text) {
        avatarCueEl.hidden = false;
        avatarCueEl.textContent = `Speaker: ${message.text}`;
      }
    }
    if (message.type === 'SIGNBRIDGE_INVITE') {
      root.classList.add('is-invite');
      inviteActions.hidden = false;
      statusEl.textContent = 'Caption invitation · English';
      textEl.textContent = 'Another SignBridge user in this call invited you to enable live English captions.';
    }
    if (message.type === 'SIGNBRIDGE_REMOVE') {
      root.remove();
      style.remove();
      window.__signbridgeCaptionInstalled = false;
    }
  });
})();
