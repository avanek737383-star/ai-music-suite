// State Management
let currentTrack = null;
let savedTracks = [];
let audioPlayer = new Audio();
let audioContext = null;
let analyser = null;
let mediaSource = null;
let visualizerInterval = null;
let lyricHighlightInterval = null;
let isPlaying = false;
let selectedModel = 'ACE-Step 1.5';
let selectedGenre = 'Synthwave';
let lyricLines = []; // Array of lines with words and timings
let refAudioBase64 = null; // Stores loaded reference audio clip

// Default Lyrics
const defaultLyrics = `[Verse]
We walk through the neon rain
Electronic pulses in our brain
ACE-STEP flows in the night
HeartMuLa shines so bright

[Chorus]
AetherSynth rising up high
Voices singing to the sky
Generative dreams, custom beat
Synthesis now is complete`;

// DOM Elements
const modelBtns = document.querySelectorAll('.model-btn');
const genreBtns = document.querySelectorAll('.genre-btn');
const customGenreInput = document.getElementById('customGenreInput');
const vocalSelect = document.getElementById('vocalSelect');
const loraSelect = document.getElementById('loraSelect');
const refreshLorasBtn = document.getElementById('refreshLorasBtn');
const bpmSlider = document.getElementById('bpmSlider');
const bpmValue = document.getElementById('bpmValue');
const autoBpmCheckbox = document.getElementById('autoBpmCheckbox');
const durationSlider = document.getElementById('durationSlider');
const durationValue = document.getElementById('durationValue');
const autoDurationCheckbox = document.getElementById('autoDurationCheckbox');
const trackTitleInput = document.getElementById('trackTitleInput');
const lyricsArea = document.getElementById('lyricsArea');
const insertTagsBtn = document.getElementById('insertTagsBtn');
const generateBtn = document.getElementById('generateBtn');

// Voice training modal elements
const trainingGuideBtn = document.getElementById('trainingGuideBtn');
const closeTrainingGuideBtn = document.getElementById('closeTrainingGuideBtn');
const modalDismissBtn = document.getElementById('modalDismissBtn');
const trainingGuideModal = document.getElementById('trainingGuideModal');
const launchTrainingBtn = document.getElementById('launchTrainingBtn');

// File Upload Elements
const dropZone = document.getElementById('dropZone');
const refAudioFile = document.getElementById('refAudioFile');
const refPreviewContainer = document.getElementById('refPreviewContainer');
const refPreview = document.getElementById('refPreview');
const removeRefBtn = document.getElementById('removeRefBtn');
const refAudioPathInput = document.getElementById('refAudioPathInput');

// Monitor States
const monitorIdle = document.getElementById('monitor-idle');
const monitorLoading = document.getElementById('monitor-loading');
const monitorPlayer = document.getElementById('monitor-player');
const progressBarFill = document.getElementById('progressBarFill');
const progressLabel = document.getElementById('generationProgressLabel');
const stepsList = document.getElementById('generationStepsList');

// Player Elements
const playerModelTag = document.getElementById('playerModelTag');
const playerGenreTag = document.getElementById('playerGenreTag');
const playerSongTitle = document.getElementById('playerSongTitle');
const playerSongArtist = document.getElementById('playerSongArtist');
const currentTimeLabel = document.getElementById('currentTimeLabel');
const totalDurationLabel = document.getElementById('totalDurationLabel');
const playerProgressBarContainer = document.getElementById('playerProgressBarContainer');
const playerProgressBarFill = document.getElementById('playerProgressBarFill');
const playBtn = document.getElementById('playBtn');
const playIcon = playBtn.querySelector('.play-icon');
const pauseIcon = playBtn.querySelector('.pause-icon');
const downloadMasterBtn = document.getElementById('downloadMasterBtn');
const lyricScrollWrapper = document.getElementById('lyricScrollWrapper');
const waveformCanvas = document.getElementById('waveformCanvas');
const canvasCtx = waveformCanvas.getContext('2d');
const libraryList = document.getElementById('libraryList');

// Initialize App
window.addEventListener('DOMContentLoaded', () => {
  lyricsArea.value = defaultLyrics;
  initEventListeners();
  loadLibrary();
  loadLoras();
  setupCanvas();
});

// Event Listeners Setup
function initEventListeners() {
  // Model Selectors
  modelBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      modelBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      selectedModel = btn.getAttribute('data-model');
    });
  });

  // Genre Selectors (Pills)
  genreBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      genreBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      selectedGenre = btn.getAttribute('data-genre');
      customGenreInput.value = ''; // Clear custom genre input when pill is clicked
    });
  });

  // Custom Genre Input
  customGenreInput.addEventListener('input', (e) => {
    const val = e.target.value.trim();
    if (val) {
      // Deselect all pills
      genreBtns.forEach(b => b.classList.remove('active'));
      selectedGenre = val;
    } else {
      // Re-enable first pill as default if empty
      genreBtns[0].classList.add('active');
      selectedGenre = genreBtns[0].getAttribute('data-genre');
    }
  });

  // BPM Slider
  bpmSlider.addEventListener('input', (e) => {
    if (!autoBpmCheckbox.checked) {
      bpmValue.textContent = e.target.value;
    }
  });

  // Auto BPM Checkbox toggle listener
  autoBpmCheckbox.addEventListener('change', () => {
    if (autoBpmCheckbox.checked) {
      bpmSlider.disabled = true;
      bpmValue.textContent = 'Auto';
    } else {
      bpmSlider.disabled = false;
      bpmValue.textContent = bpmSlider.value;
    }
  });

  // Voice training modal toggling
  trainingGuideBtn.addEventListener('click', () => {
    trainingGuideModal.classList.remove('hidden');
  });

  const closeModal = () => {
    trainingGuideModal.classList.add('hidden');
  };

  closeTrainingGuideBtn.addEventListener('click', closeModal);
  modalDismissBtn.addEventListener('click', closeModal);

  // Close modal when clicking outside content box
  trainingGuideModal.addEventListener('click', (e) => {
    if (e.target === trainingGuideModal) {
      closeModal();
    }
  });

  // Launch training UI Button
  launchTrainingBtn.addEventListener('click', async () => {
    try {
      launchTrainingBtn.disabled = true;
      const originalText = launchTrainingBtn.innerHTML;
      launchTrainingBtn.innerHTML = '<span>Launching Training Studio...</span>';
      
      const response = await fetch('/api/launch_training_ui', { method: 'POST' });
      if (!response.ok) throw new Error('Failed to launch');
      
      const data = await response.json();
      
      // Wait 3 seconds to let it initialize before opening, if it wasn't already running
      if (!data.already_running) {
        await sleep(3000);
      }
      
      window.open(data.url, '_blank');
      
      launchTrainingBtn.disabled = false;
      launchTrainingBtn.innerHTML = originalText;
    } catch (err) {
      console.error(err);
      alert('Error launching the voice training studio. Please check if start_gradio_ui_macos.sh is running in the background or try running the script manually from the terminal inside repos/ACE-Step-1.5/');
      launchTrainingBtn.disabled = false;
      launchTrainingBtn.innerHTML = '<span>Launch ACE-Step Training Studio</span>';
    }
  });

  // Duration Slider with Minute:Second formatting
  durationSlider.addEventListener('input', (e) => {
    const val = parseInt(e.target.value);
    if (val >= 60) {
      const min = Math.floor(val / 60);
      const sec = val % 60;
      durationValue.textContent = `${min}m ${sec > 0 ? sec + 's' : ''}`;
    } else {
      durationValue.textContent = `${val}s`;
    }
  });

  // Auto Duration Checkbox toggle listener
  autoDurationCheckbox.addEventListener('change', (e) => {
    if (e.target.checked) {
      durationSlider.disabled = true;
      durationValue.textContent = "Auto (fit to lyrics & ref)";
    } else {
      durationSlider.disabled = false;
      const val = parseInt(durationSlider.value);
      if (val >= 60) {
        const min = Math.floor(val / 60);
        const sec = val % 60;
        durationValue.textContent = `${min}m ${sec > 0 ? sec + 's' : ''}`;
      } else {
        durationValue.textContent = `${val}s`;
      }
    }
  });

  // Drag and drop for reference audio
  dropZone.addEventListener('click', () => refAudioFile.click());
  
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
      handleRefFileSelect(e.dataTransfer.files[0]);
    }
  });

  refAudioFile.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleRefFileSelect(e.target.files[0]);
    }
  });

  removeRefBtn.addEventListener('click', () => {
    refAudioBase64 = null;
    refAudioFile.value = '';
    refPreview.src = '';
    refPreviewContainer.classList.add('hidden');
    dropZone.classList.remove('hidden');
  });

  // Lyrics Tag helper
  insertTagsBtn.addEventListener('click', () => {
    const start = lyricsArea.selectionStart;
    const end = lyricsArea.selectionEnd;
    const text = lyricsArea.value;
    const tag = "[Chorus]\n";
    lyricsArea.value = text.substring(0, start) + tag + text.substring(end);
    lyricsArea.focus();
    lyricsArea.selectionStart = start + tag.length;
    lyricsArea.selectionEnd = start + tag.length;
  });

  // Generate Button Click
  generateBtn.addEventListener('click', handleGeneration);

  // Play/Pause button
  playBtn.addEventListener('click', togglePlayback);

  // Seek bar
  playerProgressBarContainer.addEventListener('click', handleSeek);

  // Audio player time update
  audioPlayer.addEventListener('timeupdate', updatePlaybackProgress);
  audioPlayer.addEventListener('ended', () => {
    setPlaybackState(false);
  });

  // Refresh LoRAs Button
  refreshLorasBtn.addEventListener('click', loadLoras);
}

// Handle Reference Audio Selection
function handleRefFileSelect(file) {
  if (!file.type.startsWith('audio/')) {
    alert('Please upload a valid audio file.');
    return;
  }
  
  const reader = new FileReader();
  reader.onload = (e) => {
    refAudioBase64 = e.target.result;
    refPreview.src = refAudioBase64;
    refPreviewContainer.classList.remove('hidden');
    dropZone.classList.add('hidden');
  };
  reader.readAsDataURL(file);
}

// Fetch and populate LoRAs list
async function loadLoras() {
  try {
    const response = await fetch('/api/loras?t=' + Date.now());
    if (response.ok) {
      const data = await response.json();
      loraSelect.innerHTML = '<option value="None">None (Use Default Voice)</option>';
      data.loras.forEach(lora => {
        const opt = document.createElement('option');
        opt.value = lora;
        opt.textContent = lora;
        loraSelect.appendChild(opt);
      });
    }
  } catch (err) {
    console.error('Failed to load LoRAs list:', err);
  }
}

// Canvas Visualizer Setup
function setupCanvas() {
  const scale = window.devicePixelRatio || 1;
  waveformCanvas.width = 220 * scale;
  waveformCanvas.height = 220 * scale;
  waveformCanvas.style.width = '220px';
  waveformCanvas.style.height = '220px';
  canvasCtx.scale(scale, scale);
  drawIdleVisualizer();
}

function drawIdleVisualizer() {
  canvasCtx.clearRect(0, 0, 220, 220);
  
  // Outer ring
  canvasCtx.beginPath();
  canvasCtx.arc(110, 110, 80, 0, Math.PI * 2);
  canvasCtx.strokeStyle = 'rgba(0, 240, 255, 0.15)';
  canvasCtx.lineWidth = 2;
  canvasCtx.stroke();

  // Inner ring
  canvasCtx.beginPath();
  canvasCtx.arc(110, 110, 70, 0, Math.PI * 2);
  canvasCtx.strokeStyle = 'rgba(139, 0, 255, 0.1)';
  canvasCtx.lineWidth = 1;
  canvasCtx.stroke();
}

// Start visualizer animation
function startVisualizer() {
  if (visualizerInterval) cancelAnimationFrame(visualizerInterval);
  setupWebAudio();

  const bufferLength = analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);

  function draw() {
    visualizerInterval = requestAnimationFrame(draw);
    analyser.getByteFrequencyData(dataArray);

    canvasCtx.clearRect(0, 0, 220, 220);

    const centerX = 110;
    const centerY = 110;
    const minRadius = 65;
    const maxRadius = 95;

    // Pulse center glow based on average frequency energy
    let sum = 0;
    for (let i = 0; i < bufferLength; i++) sum += dataArray[i];
    const avgEnergy = sum / bufferLength;
    const pulseFactor = avgEnergy / 255;

    // Draw central pulsing light
    let gradient = canvasCtx.createRadialGradient(centerX, centerY, 10, centerX, centerY, minRadius);
    gradient.addColorStop(0, `rgba(139, 0, 255, ${0.1 + pulseFactor * 0.2})`);
    gradient.addColorStop(0.6, `rgba(0, 240, 255, ${pulseFactor * 0.08})`);
    gradient.addColorStop(1, 'rgba(0,0,0,0)');
    canvasCtx.fillStyle = gradient;
    canvasCtx.beginPath();
    canvasCtx.arc(centerX, centerY, minRadius, 0, Math.PI * 2);
    canvasCtx.fill();

    // Draw circular spectrum
    const barsCount = 64;
    for (let i = 0; i < barsCount; i++) {
      const dataIndex = Math.floor((i < barsCount / 2 ? i : barsCount - i) * (bufferLength / (barsCount / 2)));
      const value = dataArray[dataIndex] || 0;
      const percent = value / 255;
      
      const angle = (i / barsCount) * Math.PI * 2;
      const currentMinRadius = minRadius + pulseFactor * 5;
      const currentMaxRadius = currentMinRadius + percent * (maxRadius - currentMinRadius);

      const x1 = centerX + Math.cos(angle) * currentMinRadius;
      const y1 = centerY + Math.sin(angle) * currentMinRadius;
      const x2 = centerX + Math.cos(angle) * currentMaxRadius;
      const y2 = centerY + Math.sin(angle) * currentMaxRadius;

      canvasCtx.beginPath();
      canvasCtx.moveTo(x1, y1);
      canvasCtx.lineTo(x2, y2);
      
      // Gradient stroke
      const strokeGrad = canvasCtx.createLinearGradient(x1, y1, x2, y2);
      strokeGrad.addColorStop(0, '#00f0ff');
      strokeGrad.addColorStop(0.5, '#8b00ff');
      strokeGrad.addColorStop(1, '#ff007f');
      
      canvasCtx.strokeStyle = strokeGrad;
      canvasCtx.lineWidth = 2.5;
      canvasCtx.lineCap = 'round';
      canvasCtx.stroke();
    }

    // Outer orbiting ring
    canvasCtx.beginPath();
    canvasCtx.arc(centerX, centerY, minRadius + 5, 0, Math.PI * 2);
    canvasCtx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    canvasCtx.lineWidth = 1;
    canvasCtx.stroke();
  }

  draw();
}

// Setup WebAudio context for monitoring
function setupWebAudio() {
  if (!audioContext) {
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.75;
    
    mediaSource = audioContext.createMediaElementSource(audioPlayer);
    mediaSource.connect(analyser);
    analyser.connect(audioContext.destination);
  }
}

// Load library from local JSON
async function loadLibrary() {
  try {
    const response = await fetch('/saved_tracks.json?t=' + Date.now());
    if (response.ok) {
      savedTracks = await response.json();
      renderLibrary();
    }
  } catch (err) {
    console.error('Failed to load library:', err);
  }
}

// Render library list
function renderLibrary() {
  if (savedTracks.length === 0) {
    libraryList.innerHTML = `
      <div class="library-empty">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1" class="folder-icon">
          <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path>
        </svg>
        <p>No tracks in local library. Generate songs above to save them here.</p>
      </div>
    `;
    return;
  }

  libraryList.innerHTML = '';
  savedTracks.forEach(track => {
    const item = document.createElement('div');
    item.className = 'library-item';
    
    let coverStyle = '';
    if (track.genre === 'Synthwave') coverStyle = 'background: linear-gradient(135deg, #ff007f, #8b00ff)';
    else if (track.genre === 'Cyberpunk') coverStyle = 'background: linear-gradient(135deg, #00f0ff, #8b00ff)';
    else if (track.genre === 'Lo-Fi Beats') coverStyle = 'background: linear-gradient(135deg, #f39c12, #d35400)';
    else if (track.genre === 'Acoustic Indie') coverStyle = 'background: linear-gradient(135deg, #2ecc71, #27ae60)';
    else coverStyle = 'background: linear-gradient(135deg, #3498db, #9b59b6)';

    item.innerHTML = `
      <div class="library-item-left">
        <div class="cover-art-art" style="${coverStyle}">♫</div>
        <div class="item-info">
          <span class="item-title">${escapeHTML(track.title)}</span>
          <div class="item-details">
            <span>${escapeHTML(track.genre)}</span>
            <span>•</span>
            <span>${escapeHTML(track.model)}</span>
            <span>•</span>
            <span>${track.date.split(' ')[0]}</span>
          </div>
        </div>
      </div>
      <div class="library-item-actions">
        <button class="icon-btn download" title="Download Master File">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
            <polyline points="7 10 12 15 17 10"></polyline>
            <line x1="12" y1="15" x2="12" y2="3"></line>
          </svg>
        </button>
        <button class="icon-btn delete" title="Delete Track">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polyline points="3 6 5 6 21 6"></polyline>
            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
          </svg>
        </button>
      </div>
    `;

    item.addEventListener('click', (e) => {
      if (e.target.closest('.icon-btn')) return;
      loadTrackIntoPlayer(track);
    });

    item.querySelector('.download').addEventListener('click', () => {
      const a = document.createElement('a');
      a.href = track.url;
      a.download = `${track.title}.wav`;
      a.click();
    });

    item.querySelector('.delete').addEventListener('click', async () => {
      if (confirm(`Are you sure you want to delete "${track.title}"?`)) {
        await deleteTrack(track.id);
      }
    });

    libraryList.appendChild(item);
  });
}

// Load a saved track into player
function loadTrackIntoPlayer(track) {
  setPlaybackState(false);
  currentTrack = track;

  // Update Player Metadata
  playerSongTitle.textContent = track.title;
  playerSongArtist.textContent = `AetherSynth Engine • ${track.bpm} BPM • Vocal: ${track.vocal}`;
  playerModelTag.textContent = track.model;
  playerGenreTag.textContent = track.genre;
  playerGenreTag.className = 'badge genre-badge';
  
  if (track.genre === 'Synthwave') playerGenreTag.style.borderColor = '#ff007f';
  else if (track.genre === 'Cyberpunk') playerGenreTag.style.borderColor = '#8b00ff';
  else if (track.genre === 'Lo-Fi Beats') playerGenreTag.style.borderColor = '#f39c12';
  else playerGenreTag.style.borderColor = '#2ecc71';

  // Load Audio
  audioPlayer.src = track.url;
  audioPlayer.load();

  // Reset Progress UI
  playerProgressBarFill.style.width = '0%';
  currentTimeLabel.textContent = '0:00';
  
  audioPlayer.addEventListener('loadedmetadata', () => {
    totalDurationLabel.textContent = formatTime(audioPlayer.duration);
  }, { once: true });

  // Update Download button link
  downloadMasterBtn.href = track.url;
  downloadMasterBtn.download = `${track.title}.wav`;

  // Parse and display lyrics scroll
  setupLyricsDisplay(track.lyrics, track.bpm);

  // Switch to Player panel
  showMonitorState('player');
}

// Set up lyrics highlight display
function setupLyricsDisplay(lyrics, bpm) {
  lyricScrollWrapper.innerHTML = '';
  
  const cleanLyrics = lyrics.replace(/\[.*?\]/g, '').trim();
  const lines = cleanLyrics.split('\n').map(l => l.trim()).filter(l => l.length > 0);

  if (lines.length === 0) {
    lyricScrollWrapper.innerHTML = `<div class="lyric-line active">[Instrumental Track]</div>`;
    lyricLines = [];
    return;
  }

  const beatLength = 60.0 / bpm;
  const lineDuration = beatLength * 8;
  const introDuration = beatLength * 4;

  lyricLines = lines.map((line, index) => {
    const startTime = introDuration + index * lineDuration;
    const endTime = startTime + lineDuration - 0.5;

    const lineElement = document.createElement('div');
    lineElement.className = 'lyric-line';
    lineElement.textContent = line;
    lyricScrollWrapper.appendChild(lineElement);

    return {
      element: lineElement,
      start: startTime,
      end: endTime,
      index: index
    };
  });
}

// Update Highlight Line
function updateLyricSync(currentTime) {
  if (lyricLines.length === 0) return;

  let activeIndex = -1;
  lyricLines.forEach((line) => {
    if (currentTime >= line.start && currentTime <= line.end) {
      activeIndex = line.index;
      line.element.classList.add('active');
    } else {
      line.element.classList.remove('active');
    }
  });

  if (activeIndex !== -1) {
    const containerHeight = 100;
    const lineHeight = 22;
    const targetOffset = -(activeIndex * lineHeight) + (containerHeight / 2 - lineHeight / 2) - 35;
    lyricScrollWrapper.style.transform = `translateY(${targetOffset}px)`;
  }
}

// Delete track
async function deleteTrack(trackId) {
  try {
    const response = await fetch('/api/delete_track', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: trackId })
    });

    if (response.ok) {
      await loadLibrary();
      if (currentTrack && currentTrack.id === trackId) {
        setPlaybackState(false);
        currentTrack = null;
        showMonitorState('idle');
      }
    }
  } catch (err) {
    alert('Error deleting track from server.');
  }
}

// Handle AI Generation click (Calls real Python backend API)
async function handleGeneration() {
  const title = trackTitleInput.value.trim() || 'Custom Neural Beat';
  const lyrics = lyricsArea.value.trim();
  const vocal = vocalSelect.value;
  
  let bpm = parseInt(bpmSlider.value);
  if (autoBpmCheckbox.checked) {
    bpm = 0; // 0 tells the server to auto-generate
  }
  
  let duration = parseInt(durationSlider.value);
  
  // Auto-calculate duration if checked
  if (autoDurationCheckbox.checked) {
    const cleanLyrics = lyrics.replace(/\[.*?\]/g, '').trim();
    const lines = cleanLyrics.split('\n').map(l => l.trim()).filter(l => l.length > 0);
    const lineCount = lines.length || 1;
    
    // Beats calculation: 4 (intro) + (lines * 8) + 4 (outro) = 8 + lineCount * 8
    const totalBeats = 8 + (lineCount * 8);
    
    // Estimate BPM for duration calculation if Auto BPM is selected
    let estBpm = bpm;
    if (estBpm <= 0) {
      const g = selectedGenre.toLowerCase();
      if (g.includes('synthwave')) estBpm = 120;
      else if (g.includes('lo-fi') || g.includes('lofi')) estBpm = 80;
      else if (g.includes('cyberpunk')) estBpm = 135;
      else if (g.includes('acoustic') || g.includes('indie')) estBpm = 100;
      else if (g.includes('ambient') || g.includes('dream')) estBpm = 70;
      else estBpm = 110;
    }
    
    const lyricDuration = (totalBeats * 60) / estBpm;
    
    // Pick the lyric-based duration and fit to bounds
    duration = Math.max(10, Math.ceil(lyricDuration));
    console.log(`Auto duration calculated: ${duration}s (Based on estimated BPM: ${estBpm})`);
  }

  showMonitorState('loading');
  resetGenerationSteps();

  try {
    // 1. Step 1 (Phonemes)
    setStepState('step1', 'active');
    updateProgress(15, 'Synthesizing voice phonetic map...');
    await sleep(1500);
    setStepState('step1', 'complete');

    // 2. Step 2 (Acoustic Pitch Mapping)
    setStepState('step2', 'active');
    updateProgress(40, 'Mapping pitch parameters...');
    await sleep(1800);
    setStepState('step2', 'complete');

    // 3. Step 3 (Diffusion Generation via backend)
    setStepState('step3', 'active');
    updateProgress(70, 'Running audio diffusion engine...');
    
    // API request to Python server backend
    const response = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: title,
        lyrics: lyrics,
        genre: selectedGenre,
        bpm: bpm,
        duration: duration,
        model: selectedModel,
        vocal: vocal,
        refAudio: refAudioBase64,
        refAudioPath: refAudioPathInput.value.trim() || null,
        lora: loraSelect.value !== 'None' ? loraSelect.value : null
      })
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || 'Server generation error');
    }
    
    const result = await response.json();
    setStepState('step3', 'complete');

    // 4. Step 4 (Mastering / Catalog)
    setStepState('step4', 'active');
    updateProgress(90, 'Applying master EQ and saving to library...');
    await sleep(1000);
    setStepState('step4', 'complete');
    updateProgress(100, 'Generation Complete!');
    await sleep(500);

    // Reload library & Load new track
    await loadLibrary();
    const newTrack = result.track;
    loadTrackIntoPlayer(newTrack);

  } catch (err) {
    console.error(err);
    alert('Error generating song: ' + err.message);
    showMonitorState('idle');
  }
}

// Helpers
function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function updateProgress(percent, label) {
  progressBarFill.style.width = `${percent}%`;
  progressLabel.textContent = label;
}

function setStepState(stepId, state) {
  const step = document.getElementById(stepId);
  step.className = `step ${state}`;
}

function resetGenerationSteps() {
  updateProgress(0, 'Initializing...');
  setStepState('step1', '');
  setStepState('step2', '');
  setStepState('step3', '');
  setStepState('step4', '');
}

function showMonitorState(state) {
  monitorIdle.classList.remove('active');
  monitorLoading.classList.remove('active');
  monitorPlayer.classList.remove('active');

  if (state === 'idle') monitorIdle.classList.add('active');
  else if (state === 'loading') monitorLoading.classList.add('active');
  else if (state === 'player') monitorPlayer.classList.add('active');
}

// Playback handling
function togglePlayback() {
  setupWebAudio();
  if (audioContext && audioContext.state === 'suspended') {
    audioContext.resume();
  }

  if (isPlaying) {
    audioPlayer.pause();
    setPlaybackState(false);
  } else {
    audioPlayer.play().then(() => {
      setPlaybackState(true);
    }).catch(err => {
      console.error('Playback error:', err);
    });
  }
}

function setPlaybackState(playing) {
  isPlaying = playing;
  if (playing) {
    playIcon.classList.add('hidden');
    pauseIcon.classList.remove('hidden');
    startVisualizer();
    lyricHighlightInterval = setInterval(() => {
      updateLyricSync(audioPlayer.currentTime);
    }, 100);
  } else {
    playIcon.classList.remove('hidden');
    pauseIcon.classList.add('hidden');
    if (visualizerInterval) cancelAnimationFrame(visualizerInterval);
    if (lyricHighlightInterval) clearInterval(lyricHighlightInterval);
    drawIdleVisualizer();
  }
}

function updatePlaybackProgress() {
  const current = audioPlayer.currentTime;
  const duration = audioPlayer.duration || 0;
  if (duration > 0) {
    const percent = (current / duration) * 100;
    playerProgressBarFill.style.width = `${percent}%`;
    currentTimeLabel.textContent = formatTime(current);
  }
}

function handleSeek(e) {
  const rect = playerProgressBarContainer.getBoundingClientRect();
  const clickX = e.clientX - rect.left;
  const width = rect.width;
  const percent = clickX / width;
  
  if (audioPlayer.duration) {
    audioPlayer.currentTime = percent * audioPlayer.duration;
    updatePlaybackProgress();
    updateLyricSync(audioPlayer.currentTime);
  }
}

function formatTime(seconds) {
  if (isNaN(seconds)) return '0:00';
  const min = Math.floor(seconds / 60);
  const sec = Math.floor(seconds % 60);
  return `${min}:${sec < 10 ? '0' : ''}${sec}`;
}

function escapeHTML(str) {
  return str.replace(/[&<>'"]/g, 
    tag => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      "'": '&#39;',
      '"': '&quot;'
    }[tag] || tag)
  );
}
