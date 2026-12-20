(() => {
  if (window.__signbridgeCaptionInstalled) return;
  window.__signbridgeCaptionInstalled = true;
  const root = document.createElement('div');
  root.id = 'signbridge-caption-overlay';
  root.innerHTML = '<div class="sb-caption-brand"><span class="sb-caption-dot"></span> SignBridge <span class="sb-caption-status">Live ISL alphabet caption</span></div><div class="sb-caption-text" aria-live="polite"></div>';
  const style = document.createElement('style');
  style.textContent = '#signbridge-caption-overlay{position:fixed;z-index:2147483647;left:50%;bottom:92px;transform:translateX(-50%);min-width:280px;max-width:min(80vw,680px);padding:11px 17px 13px;border:1px solid #b8d8ce;border-radius:14px;background:rgba(250,255,252,.96);box-shadow:0 8px 28px #071c1850;color:#17352e;font:600 22px/1.35 system-ui,sans-serif;text-align:center;pointer-events:none;backdrop-filter:blur(12px)}#signbridge-caption-overlay .sb-caption-brand{display:flex;align-items:center;justify-content:center;gap:7px;margin-bottom:5px;color:#71847c;font-size:10px;font-weight:700;letter-spacing:.07em;text-transform:uppercase}#signbridge-caption-overlay .sb-caption-dot{width:7px;height:7px;border-radius:50%;background:#36a981}#signbridge-caption-overlay .sb-caption-status{font-weight:500;letter-spacing:0;text-transform:none}#signbridge-caption-overlay .sb-caption-text{min-height:1.35em}';
  document.documentElement.append(style, root);
  chrome.runtime.onMessage.addListener((message) => {
    if (message.type === 'SIGNBRIDGE_CAPTION') { root.querySelector('.sb-caption-text').textContent = message.text || 'Show an A–Z sign'; root.querySelector('.sb-caption-status').textContent = message.status || 'Live ISL alphabet caption'; }
    if (message.type === 'SIGNBRIDGE_REMOVE') { root.remove(); style.remove(); window.__signbridgeCaptionInstalled = false; }
  });
})();
