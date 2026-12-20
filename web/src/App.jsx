import { useEffect, useRef, useState } from 'react';

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const SOCKET_URL = API_URL.replace(/^http/, 'ws') + '/api/recognize/live';
const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

export default function App() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const previewRef = useRef('');
  const pendingFrameRef = useRef(null);
  const stablePredictionRef = useRef({ label: '', count: 0 });
  const candidateRef = useRef(null);
  const modeRef = useRef('recognize');
  const [cameraOn, setCameraOn] = useState(false);
  const [streamStatus, setStreamStatus] = useState('off');
  const [preview, setPreview] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [mode, setMode] = useState('recognize');
  const [signerId, setSignerId] = useState('signer_01');
  const [sessionId, setSessionId] = useState('session_01');
  const [candidate, setCandidate] = useState(null);
  const [correctionLabel, setCorrectionLabel] = useState('A');
  const [savingSample, setSavingSample] = useState(false);
  const [correctingCandidate, setCorrectingCandidate] = useState(false);
  const [sampleStatus, setSampleStatus] = useState('');
  modeRef.current = mode;

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (previewRef.current.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
    if (candidateRef.current?.url) URL.revokeObjectURL(candidateRef.current.url);
  }, []);

  useEffect(() => {
    if (!cameraOn) return undefined;

    let active = true;
    let framePending = false;
    const socket = new WebSocket(SOCKET_URL);
    socket.binaryType = 'arraybuffer';
    setStreamStatus('connecting');

    socket.onopen = () => {
      if (active) setStreamStatus('live');
    };
    socket.onmessage = (event) => {
      framePending = false;
      if (!active) return;
      try {
        const result = JSON.parse(event.data);
        const frame = pendingFrameRef.current;
        pendingFrameRef.current = null;
        setPrediction(result);
        if (modeRef.current === 'collect' && result.detected && frame && !candidateRef.current) {
          const previous = stablePredictionRef.current;
          // Gate on a hand being present for several frames, not on the model
          // agreeing with itself. Hard letters can be misclassified or jitter.
          const next = { label: result.label, count: previous.count + 1 };
          stablePredictionRef.current = next;
          if (next.count >= 4) {
            const item = { blob: frame, label: result.label, url: URL.createObjectURL(frame) };
            candidateRef.current = item;
            setCandidate(item);
            setCorrectionLabel(result.label);
            setCorrectingCandidate(false);
            setSampleStatus('');
            stablePredictionRef.current = { label: '', count: 0 };
          }
        } else if (!result.detected) {
          stablePredictionRef.current = { label: '', count: 0 };
        }
      } catch {
        setError('The recognition service returned an unreadable response.');
      }
    };
    socket.onerror = () => {
      if (active) {
        setStreamStatus('error');
        setError('Could not connect to live recognition. Check that the backend is running.');
      }
    };
    socket.onclose = () => {
      if (active) setStreamStatus('disconnected');
    };

    const timer = window.setInterval(() => {
      const video = videoRef.current;
      if (!active || socket.readyState !== WebSocket.OPEN || framePending || !video?.videoWidth) return;

      const width = Math.min(video.videoWidth, 640);
      const height = Math.round(video.videoHeight * width / video.videoWidth);
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext('2d');
      if (!context) return;
      context.drawImage(video, 0, 0, width, height);
      framePending = true;
      canvas.toBlob((blob) => {
        if (!blob || !active || socket.readyState !== WebSocket.OPEN) {
          framePending = false;
          return;
        }
        pendingFrameRef.current = blob;
        socket.send(blob);
      }, 'image/jpeg', 0.68);
    }, 250);

    return () => {
      active = false;
      window.clearInterval(timer);
      if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) socket.close();
      setStreamStatus('off');
    };
    // The stream only starts/stops when cameraOn changes.
  }, [cameraOn]);

  async function startCamera() {
    setError('');
    setPrediction(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
      if (previewRef.current.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
      previewRef.current = '';
      setPreview('');
      setCameraOn(true);
    } catch {
      setError('Camera access was unavailable. You can still choose an image file.');
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
    setStreamStatus('off');
  }

  async function recognizeImage(blob, filename) {
    setBusy(true);
    setError('');
    setPrediction(null);
    const nextPreview = URL.createObjectURL(blob);
    if (previewRef.current.startsWith('blob:')) URL.revokeObjectURL(previewRef.current);
    previewRef.current = nextPreview;
    setPreview(nextPreview);
    try {
      const form = new FormData();
      form.append('file', blob, filename);
      const response = await fetch(`${API_URL}/api/recognize/static`, { method: 'POST', body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Recognition failed.');
      setPrediction(body);
    } catch (err) {
      setError(err.message || 'Could not reach the SignBridge API. Is the backend running?');
    } finally {
      setBusy(false);
    }
  }

  async function saveCandidate(label) {
    const item = candidateRef.current;
    if (!item) return;
    setSavingSample(true);
    setSampleStatus('Saving confirmed example locally…');
    try {
      const form = new FormData();
      form.append('file', item.blob, `${label.toLowerCase()}-sample.jpg`);
      form.append('label', label);
      form.append('signer_id', signerId);
      form.append('session_id', sessionId);
      const response = await fetch(`${API_URL}/api/recognize/static-samples`, { method: 'POST', body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Could not save sample.');
      setSampleStatus(`Saved as ${label}. ${body.session_sample_count} sample${body.session_sample_count === 1 ? '' : 's'} for this letter in this session.`);
      if (item.url) URL.revokeObjectURL(item.url);
      candidateRef.current = null;
      setCandidate(null);
      setCorrectingCandidate(false);
      stablePredictionRef.current = { label: '', count: 0 };
    } catch (err) {
      setSampleStatus(err.message || 'Could not reach the local backend.');
    } finally {
      setSavingSample(false);
    }
  }

  function discardCandidate() {
    if (candidateRef.current?.url) URL.revokeObjectURL(candidateRef.current.url);
    candidateRef.current = null;
    setCandidate(null);
    setCorrectingCandidate(false);
    setSampleStatus('Discarded. Waiting for the next stable prediction.');
    stablePredictionRef.current = { label: '', count: 0 };
  }

  function chooseImage(event) {
    const file = event.target.files?.[0];
    if (file) {
      if (cameraOn) stopCamera();
      recognizeImage(file, file.name);
    }
    event.target.value = '';
  }

  const liveLabel = streamStatus === 'live' ? 'Recognizing live' : streamStatus === 'connecting' ? 'Connecting…' : streamStatus === 'error' ? 'Connection issue' : streamStatus === 'disconnected' ? 'Disconnected' : cameraOn ? 'Starting…' : 'Camera off';

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="SignBridge home">
          <span className="brand-mark" aria-hidden="true">S</span>
          <span>SignBridge</span>
        </a>
        <span className="prototype-tag"><i /> Research prototype</span>
      </header>

      <section className="intro" id="top">
        <div className="eyebrow"><span>01</span> LIVE STATIC ALPHABET RECOGNITION</div>
        <h1>Sign naturally.<br /><em>See each letter.</em></h1>
        <p className="intro-copy">Start the camera and hold an ISL fingerspelling pose. SignBridge samples frames continuously and updates the prediction as your hand changes.</p>
      </section>

      <section className="workspace" aria-label="Live static alphabet recognition demo">
        <div className="capture-card">
          <div className="card-heading">
            <div>
              <span className="section-kicker">LIVE CAMERA INPUT</span>
              <h2>Your hand, in frame</h2>
            </div>
            <span className={`live-status ${streamStatus === 'live' ? 'is-live' : ''}`}><i />{liveLabel}</span>
          </div>
          <div className="mode-switch" role="group" aria-label="Camera mode">
            <button type="button" className={mode === 'recognize' ? 'selected' : ''} aria-pressed={mode === 'recognize'} onClick={() => setMode('recognize')}>Recognize</button>
            <button type="button" className={mode === 'collect' ? 'selected' : ''} aria-pressed={mode === 'collect'} onClick={() => { setMode('collect'); setSampleStatus(''); stablePredictionRef.current = { label: '', count: 0 }; }}>Collect examples</button>
          </div>
          <div className="camera-stage">
            <video ref={videoRef} className={cameraOn ? '' : 'is-hidden'} autoPlay playsInline muted aria-label="Live camera preview" />
            {!cameraOn && preview ? <img className="preview-image" src={preview} alt="Image selected for recognition" /> : null}
            {!cameraOn && !preview ? (
              <div className="camera-placeholder">
                <div className="hand-outline" aria-hidden="true">✳</div>
                <p>Place your hand where the camera<br />can see the full sign.</p>
                <span>Good light helps the hand detector.</span>
              </div>
            ) : null}
            {cameraOn ? <div className="frame-hint"><span /> Hold a pose or change letters</div> : null}
          </div>
          <div className="capture-actions">
            {cameraOn ? (
              <button className="button button-quiet" onClick={stopCamera}>Stop live recognition</button>
            ) : (
              <button className="button button-primary" onClick={startCamera}>
                <span className="camera-icon" aria-hidden="true" /> Start live recognition
              </button>
            )}
            <label className="button button-outline upload-button">
              <span aria-hidden="true">↑</span> Choose image instead
              <input type="file" accept="image/*" onChange={chooseImage} />
            </label>
          </div>
          {mode === 'collect' ? (
            <div className="collection-panel">
              <div>
                <span className="section-kicker">CONFIRM EXAMPLES</span>
                <p>After a hand stays in view for four frames, the app freezes one image and asks you to confirm or correct the model’s label. Nothing is saved until you confirm or correct it.</p>
              </div>
              <div className="collection-fields">
                <label>Signer ID
                  <input value={signerId} onChange={(event) => setSignerId(event.target.value)} maxLength={32} />
                </label>
                <label>Session ID
                  <input value={sessionId} onChange={(event) => setSessionId(event.target.value)} maxLength={32} />
                </label>
              </div>
              {candidate ? (
                <div className="candidate-review">
                  <img src={candidate.url} alt={`Automatically captured frame predicted as ${candidate.label}`} />
                  <div className="candidate-content">
                    <strong>Model predicted {candidate.label}. Is that correct?</strong>
                    {!correctingCandidate ? (
                      <div className="collection-footer">
                        <button className="button button-primary" onClick={() => saveCandidate(candidate.label)} disabled={savingSample}>{savingSample ? 'Saving…' : `Yes, save as ${candidate.label}`}</button>
                        <button className="button button-outline" onClick={() => { setCorrectionLabel(candidate.label); setCorrectingCandidate(true); }} disabled={savingSample}>No, correct it</button>
                        <button className="button button-quiet" onClick={discardCandidate} disabled={savingSample}>Discard</button>
                      </div>
                    ) : (
                      <div className="collection-footer">
                        <label className="correction-select">Correct letter
                          <select value={correctionLabel} onChange={(event) => setCorrectionLabel(event.target.value)}>
                            {ALPHABET.map((letter) => <option key={letter} value={letter}>{letter}</option>)}
                          </select>
                        </label>
                        <button className="button button-primary" onClick={() => saveCandidate(correctionLabel)} disabled={savingSample}>{savingSample ? 'Saving…' : `Save as ${correctionLabel}`}</button>
                        <button className="button button-quiet" onClick={discardCandidate} disabled={savingSample}>Discard</button>
                      </div>
                    )}
                  </div>
                </div>
              ) : <p className="sample-status">{savingSample ? 'Saving…' : 'Waiting for a hand to stay in view…'}</p>}
              <span className="local-only">Confirmed examples are saved only on this computer.</span>
              {sampleStatus ? <p className="sample-status" role="status">{sampleStatus}</p> : null}
            </div>
          ) : null}
          {cameraOn && streamStatus === 'live' && mode === 'recognize' ? <p className="stream-note">Frames are sampled a few times per second. Keep your hand visible for the prediction to update.</p> : null}
          {error ? <p className="notice notice-error" role="alert">{error}</p> : null}
        </div>

        <aside className="result-card" aria-live="polite">
          <div className="result-topline">
            <span className="section-kicker">LATEST PREDICTION</span>
            <span className="model-chip"><i /> LOCAL MODEL</span>
          </div>
          <div className={`letter-display ${prediction?.detected ? 'has-result' : ''}`}>
            {busy ? <span className="loading-ring" aria-label="Analyzing" /> : prediction?.detected ? prediction.label : <span className="letter-placeholder">—</span>}
          </div>
          <h2>{busy ? 'Reading image…' : prediction?.detected ? 'Predicted letter' : prediction ? 'No hand detected' : cameraOn ? 'Watching for a hand' : 'Waiting for a sign'}</h2>
          <p className="result-copy">
            {busy ? 'The image is being checked by the hand landmark model.' : prediction?.message || 'The prediction will update automatically while live recognition is running.'}
          </p>
          <div className="result-divider" />
          <div className="scope-note">
            <span className="scope-icon" aria-hidden="true">i</span>
            <p>This prototype recognizes static hand poses. It does not recognize movement or translate words and sentences.</p>
          </div>
        </aside>
      </section>

      <footer className="footer">
        <span>SignBridge · ISL alphabet prototype</span>
        <span>Camera frames are processed by the local development backend.</span>
      </footer>
    </main>
  );
}
