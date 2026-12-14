(() => {
  const RECORD_DURATION_MS = 4000;
  const RING_CIRCUMFERENCE = 2 * Math.PI * 102;

  const modelGrid = document.getElementById("model-grid");
  const selectedModelHint = document.getElementById("selected-model-hint");
  const orbWrapper = document.getElementById("orb-wrapper");
  const progressRingFill = document.getElementById("progress-ring-fill");
  const shazamBtn = document.getElementById("shazam-btn");
  const shazamBtnIcon = document.getElementById("shazam-btn-icon");
  const shazamBtnLabel = document.getElementById("shazam-btn-label");
  const statusText = document.getElementById("status-text");
  const vuMeter = document.getElementById("vu-meter");
  const vuBars = Array.from(vuMeter.querySelectorAll("span"));
  const fileInput = document.getElementById("file-input");
  const dropZone = document.getElementById("drop-zone");
  const toggleSamplesBtn = document.getElementById("toggle-samples-btn");
  const samplesDrawer = document.getElementById("samples-drawer");
  const samplesGrid = document.getElementById("samples-grid");
  const refreshSamplesBtn = document.getElementById("refresh-samples-btn");
  const emptyState = document.getElementById("empty-state");
  const resultContent = document.getElementById("result-content");
  const historyPanel = document.getElementById("history-panel");
  const historyList = document.getElementById("history-list");
  const clearHistoryBtn = document.getElementById("clear-history-btn");

  let catalog = [];
  let selectedModelId = "svm";
  let isRecording = false;
  let isAnalyzing = false;
  let activeAudioCtx = null;
  let activeStream = null;
  let activeProcessor = null;
  let recordedChunks = [];
  let recordedSampleRate = 32000;
  let recordTimer = null;
  let animFrame = null;
  let recordStartTs = 0;
  let lastAudioUrl = null;
  const historyItems = [];

  // ---------------------------------------------------------------------------
  // 1. Chargement du catalogue des IA
  // ---------------------------------------------------------------------------
  async function loadModels() {
    const res = await fetch("/api/models");
    const data = await res.json();
    catalog = data.models || [];

    const firstAvailable = catalog.find((m) => m.available);
    if (firstAvailable && !catalog.some((m) => m.id === selectedModelId && m.available)) {
      selectedModelId = firstAvailable.id;
    }
    renderModelCards();
  }

  function renderModelCards() {
    modelGrid.innerHTML = "";

    catalog.forEach((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "model-card" + (selectedModelId === m.id ? " active" : "");
      btn.disabled = !m.available;

      const accBadge =
        m.accuracy != null ? `<span class="model-acc">${m.accuracy}%</span>` : "";
      const metaParts = [];
      if (m.avg_ms != null) metaParts.push(`~${Math.round(m.avg_ms)} ms`);
      if (m.size_mb != null) metaParts.push(`${m.size_mb} Mo`);

      btn.innerHTML = `
        <div class="model-card-top">
          <span class="model-name">${m.name}</span>
          ${accBadge}
        </div>
        <span class="model-sub">${m.subtitle}</span>
        ${
          m.available
            ? `<span class="model-meta">${metaParts.join(" · ") || m.family}</span>`
            : `<span class="model-reason">${m.reason || "Indisponible"}</span>`
        }
      `;

      btn.addEventListener("click", () => {
        selectedModelId = m.id;
        renderModelCards();
        updateModelHint();
      });
      modelGrid.appendChild(btn);
    });

    // Carte spéciale "Comparer toutes les IA"
    const availableCount = catalog.filter((m) => m.available).length;
    const compareBtn = document.createElement("button");
    compareBtn.type = "button";
    compareBtn.className =
      "model-card compare-card" + (selectedModelId === "all" ? " active" : "");
    compareBtn.disabled = availableCount < 2;
    compareBtn.innerHTML = `
      <div class="model-card-top">
        <span class="model-name">⚡ Comparer tout</span>
        <span class="model-acc compare-badge">${availableCount} IA</span>
      </div>
      <span class="model-sub">Compare prédictions & temps en direct</span>
      <span class="model-meta">Idéal pour la soutenance</span>
    `;
    compareBtn.addEventListener("click", () => {
      selectedModelId = "all";
      renderModelCards();
      updateModelHint();
    });
    modelGrid.appendChild(compareBtn);

    updateModelHint();
  }

  function updateModelHint() {
    if (selectedModelId === "all") {
      selectedModelHint.textContent = "Mode comparateur : toutes les IA disponibles répondront sur le même son";
      return;
    }
    const found = catalog.find((m) => m.id === selectedModelId);
    if (found) {
      selectedModelHint.textContent = `IA active : ${found.name} (${found.family})`;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Encodeur WAV 16-bit PCM natif (fonctionne sans ffmpeg sous Windows)
  // ---------------------------------------------------------------------------
  function mergeFloat32(chunks) {
    const totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLength);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    return merged;
  }

  function encodeWavBlob(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }

    return new Blob([buffer], { type: "audio/wav" });
  }

  // Convertit si possible un fichier uploadé (.mp3, .m4a, etc.) en WAV côté navigateur
  async function normalizeUploadedFile(file) {
    if (file.name.toLowerCase().endsWith(".wav")) {
      return file;
    }
    try {
      const arrayBuf = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const audioBuffer = await ctx.decodeAudioData(arrayBuf.slice(0));
      const numCh = audioBuffer.numberOfChannels;
      const len = audioBuffer.length;
      const mono = new Float32Array(len);
      for (let ch = 0; ch < numCh; ch++) {
        const chData = audioBuffer.getChannelData(ch);
        for (let i = 0; i < len; i++) {
          mono[i] += chData[i] / numCh;
        }
      }
      const sr = audioBuffer.sampleRate;
      await ctx.close();
      const wavBlob = encodeWavBlob(mono, sr);
      return new File([wavBlob], file.name.replace(/\.[^.]+$/, ".wav"), { type: "audio/wav" });
    } catch {
      return file;
    }
  }

  // ---------------------------------------------------------------------------
  // 3. Enregistrement micro type Shazam avec VU-mètre temps réel
  // ---------------------------------------------------------------------------
  async function startRecording() {
    if (isAnalyzing) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      statusText.textContent = "Microphone non disponible dans ce navigateur. Utilisez l'import audio.";
      return;
    }

    try {
      activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      activeAudioCtx = new AudioCtx();
      recordedSampleRate = activeAudioCtx.sampleRate;
      recordedChunks = [];

      const source = activeAudioCtx.createMediaStreamSource(activeStream);
      const analyser = activeAudioCtx.createAnalyser();
      analyser.fftSize = 64;
      const freqData = new Uint8Array(analyser.frequencyBinCount);

      activeProcessor = activeAudioCtx.createScriptProcessor(4096, 1, 1);
      activeProcessor.onaudioprocess = (event) => {
        if (!isRecording) return;
        recordedChunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      };

      source.connect(analyser);
      analyser.connect(activeProcessor);
      activeProcessor.connect(activeAudioCtx.destination);

      isRecording = true;
      recordStartTs = performance.now();
      orbWrapper.classList.add("listening");
      vuMeter.classList.add("active");
      shazamBtnIcon.textContent = "⏹️";
      shazamBtnLabel.textContent = "Arrêter";

      const tick = () => {
        if (!isRecording) return;
        const elapsed = performance.now() - recordStartTs;
        const ratio = Math.min(1, elapsed / RECORD_DURATION_MS);
        const remaining = Math.max(0, (RECORD_DURATION_MS - elapsed) / 1000);
        progressRingFill.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - ratio));
        statusText.textContent = `Écoute en cours… (${remaining.toFixed(1)} s) — cliquez pour analyser plus tôt`;

        analyser.getByteFrequencyData(freqData);
        vuBars.forEach((bar, i) => {
          const v = freqData[i % freqData.length] || 0;
          bar.style.height = `${Math.max(6, Math.round((v / 255) * 28))}px`;
        });

        animFrame = requestAnimationFrame(tick);
      };
      animFrame = requestAnimationFrame(tick);

      recordTimer = setTimeout(() => {
        if (isRecording) stopRecordingAndPredict();
      }, RECORD_DURATION_MS);
    } catch (err) {
      statusText.textContent = `Accès micro refusé ou impossible (${err.message}). Essayez l'import audio.`;
      cleanupRecording();
    }
  }

  function cleanupRecording() {
    isRecording = false;
    clearTimeout(recordTimer);
    cancelAnimationFrame(animFrame);
    orbWrapper.classList.remove("listening");
    vuMeter.classList.remove("active");
    vuBars.forEach((bar) => (bar.style.height = "8px"));
    progressRingFill.style.strokeDashoffset = String(RING_CIRCUMFERENCE);
    shazamBtnIcon.textContent = "🎙️";
    shazamBtnLabel.textContent = "Écouter";

    if (activeProcessor) {
      activeProcessor.disconnect();
      activeProcessor = null;
    }
    if (activeStream) {
      activeStream.getTracks().forEach((t) => t.stop());
      activeStream = null;
    }
    if (activeAudioCtx) {
      activeAudioCtx.close().catch(() => {});
      activeAudioCtx = null;
    }
  }

  async function stopRecordingAndPredict() {
    const chunksCopy = recordedChunks.slice();
    const sr = recordedSampleRate;
    cleanupRecording();

    const samples = mergeFloat32(chunksCopy);
    if (samples.length < sr * 0.2) {
      statusText.textContent = "Enregistrement trop court (< 0.2 s), réessayez.";
      return;
    }

    const wavBlob = encodeWavBlob(samples, sr);
    const audioUrl = URL.createObjectURL(wavBlob);
    const file = new File([wavBlob], "enregistrement_micro.wav", { type: "audio/wav" });
    await sendPrediction({ file, audioUrl, labelName: "Micro" });
  }

  shazamBtn.addEventListener("click", () => {
    if (isRecording) {
      stopRecordingAndPredict();
    } else {
      startRecording();
    }
  });

  // ---------------------------------------------------------------------------
  // 4. Import fichier & Drag-and-Drop
  // ---------------------------------------------------------------------------
  async function handleFileSelection(file) {
    if (!file || isAnalyzing || isRecording) return;
    statusText.textContent = `Préparation de "${file.name}"…`;
    const normalized = await normalizeUploadedFile(file);
    const audioUrl = URL.createObjectURL(normalized);
    await sendPrediction({ file: normalized, audioUrl, labelName: file.name });
  }

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) handleFileSelection(file);
    fileInput.value = "";
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = e.dataTransfer && e.dataTransfer.files[0];
    if (file) handleFileSelection(file);
  });

  // ---------------------------------------------------------------------------
  // 5. Tiroir d'échantillons du jeu de test
  // ---------------------------------------------------------------------------
  async function loadSamples() {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const samples = data.samples || [];
    samplesGrid.innerHTML = "";

    samples.forEach((s) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "sample-chip";
      chip.title = `Tester ${s.filename} (${s.animal_fr})`;
      chip.innerHTML = `<span>${s.emoji}</span><span>${s.animal_fr}</span>`;
      chip.addEventListener("click", () => {
        if (isAnalyzing || isRecording) return;
        const audioUrl = `/api/sample-audio?path=${encodeURIComponent(s.rel_path)}`;
        sendPrediction({
          samplePath: s.rel_path,
          audioUrl,
          labelName: s.filename,
          trueAnimal: s.animal,
          trueAnimalFr: s.animal_fr,
          trueEmoji: s.emoji,
        });
      });
      samplesGrid.appendChild(chip);
    });
  }

  toggleSamplesBtn.addEventListener("click", () => {
    const wasHidden = samplesDrawer.classList.toggle("hidden");
    if (!wasHidden && samplesGrid.children.length === 0) {
      loadSamples();
    }
  });
  refreshSamplesBtn.addEventListener("click", loadSamples);

  // ---------------------------------------------------------------------------
  // 6. Appel API /api/predict & affichage des résultats
  // ---------------------------------------------------------------------------
  async function sendPrediction({
    file = null,
    samplePath = null,
    audioUrl = null,
    labelName = "Audio",
    trueAnimal = null,
    trueAnimalFr = null,
    trueEmoji = null,
  }) {
    isAnalyzing = true;
    orbWrapper.classList.add("analyzing");
    shazamBtnIcon.textContent = "✨";
    shazamBtnLabel.textContent = "Analyse…";

    const activeLabel =
      selectedModelId === "all"
        ? "toutes les IA"
        : (catalog.find((m) => m.id === selectedModelId)?.name || selectedModelId);
    statusText.textContent = `Analyse de "${labelName}" par ${activeLabel}…`;

    if (lastAudioUrl && lastAudioUrl.startsWith("blob:")) {
      URL.revokeObjectURL(lastAudioUrl);
    }
    lastAudioUrl = audioUrl;

    try {
      const formData = new FormData();
      formData.append("model_id", selectedModelId);
      if (samplePath) {
        formData.append("sample_path", samplePath);
      } else if (file) {
        formData.append("audio", file, file.name);
      }

      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Erreur serveur lors de la prédiction.");
      }

      renderResult(data, { audioUrl, trueAnimal, trueAnimalFr, trueEmoji });
      statusText.textContent = "Identification terminée ! Prêt pour un autre cri d'animal.";
    } catch (err) {
      statusText.textContent = `Erreur : ${err.message}`;
    } finally {
      isAnalyzing = false;
      orbWrapper.classList.remove("analyzing");
      shazamBtnIcon.textContent = "🎙️";
      shazamBtnLabel.textContent = "Écouter";
    }
  }

  function renderResult(data, meta) {
    emptyState.classList.add("hidden");
    resultContent.classList.remove("hidden");

    const playerHtml = meta.audioUrl
      ? `
        <div class="audio-player-box">
          <span>🔊</span>
          <audio controls autoplay src="${meta.audioUrl}"></audio>
        </div>
      `
      : "";

    if (data.mode === "all") {
      const comps = data.comparisons || [];
      // Consensus majoritaire
      const votes = {};
      comps.forEach((c) => {
        const a = c.top_prediction.animal;
        votes[a] = (votes[a] || 0) + 1;
      });
      const bestChoice = comps
        .slice()
        .sort(
          (a, b) =>
            votes[b.top_prediction.animal] - votes[a.top_prediction.animal] ||
            b.top_prediction.confidence - a.top_prediction.confidence
        )[0];

      const top = bestChoice.top_prediction;
      const agreeCount = votes[top.animal];

      let truthHtml = "";
      if (meta.trueAnimal) {
        const okCount = comps.filter((c) => c.top_prediction.animal === meta.trueAnimal).length;
        const allOk = okCount === comps.length;
        truthHtml = `
          <div class="truth-banner ${okCount > 0 ? "ok" : "ko"}">
            Vrai animal (jeu de test) : ${meta.trueEmoji} ${meta.trueAnimalFr} —
            ${okCount}/${comps.length} IA ont trouvé juste${allOk ? " !" : ""}
          </div>
        `;
      }

      const rowsHtml = comps
        .map((c) => {
          const p = c.top_prediction;
          const mark = meta.trueAnimal
            ? p.animal === meta.trueAnimal
              ? " ✅"
              : " ❌"
            : "";
          return `
            <div class="compare-row">
              <div>
                <div class="compare-model-title">${c.model_name}</div>
                <div class="compare-model-time">⚡ ${c.timing.total_ms} ms (${c.timing.preprocess_ms} + ${c.timing.predict_ms} ms)</div>
              </div>
              <div class="compare-pred">
                <span>${p.emoji}</span>
                <span>${p.animal_fr}${mark}</span>
              </div>
              <div class="compare-conf">${(p.confidence * 100).toFixed(1)}%</div>
            </div>
          `;
        })
        .join("");

      resultContent.innerHTML = `
        <div class="result-hero">
          <div class="result-emoji">${top.emoji}</div>
          <div class="result-title-block">
            <div class="result-kicker">Consensus (${agreeCount}/${comps.length} IA)</div>
            <div class="result-animal-name">${top.animal_fr}</div>
            <div class="result-animal-en">${top.animal} · Source : ${data.source_name}</div>
          </div>
        </div>
        ${truthHtml}
        ${playerHtml}
        <div class="compare-grid">${rowsHtml}</div>
      `;

      pushHistory(top.emoji, top.animal_fr, `Consensus (${agreeCount}/${comps.length})`, `${Math.round(bestChoice.timing.total_ms)} ms`);
      return;
    }

    // Mode modèle unique
    const r = data.result;
    const top = r.top_prediction;
    let truthHtml = "";
    if (meta.trueAnimal) {
      const ok = top.animal === meta.trueAnimal;
      truthHtml = `
        <div class="truth-banner ${ok ? "ok" : "ko"}">
          ${ok ? "✅ Bonne prédiction !" : "❌ Raté —"} Vrai animal : ${meta.trueEmoji} ${meta.trueAnimalFr}
        </div>
      `;
    }

    const topKHtml = r.top_k
      .map((item, idx) => {
        const pct = (item.confidence * 100).toFixed(1);
        return `
          <div class="topk-row ${idx === 0 ? "is-top" : ""}">
            <div class="topk-head">
              <span>${item.emoji} <strong>${item.animal_fr}</strong> (${item.animal})</span>
              <span>${pct}%</span>
            </div>
            <div class="topk-bar-bg">
              <div class="topk-bar-fill" style="width: ${Math.max(2, item.confidence * 100)}%"></div>
            </div>
          </div>
        `;
      })
      .join("");

    resultContent.innerHTML = `
      <div class="result-hero">
        <div class="result-emoji">${top.emoji}</div>
        <div class="result-title-block">
          <div class="result-kicker">${r.model_name} · ${r.family}</div>
          <div class="result-animal-name">${top.animal_fr}</div>
          <div class="result-animal-en">${top.animal} · Source : ${data.source_name}</div>
        </div>
        <div class="confidence-pill">
          <strong>${(top.confidence * 100).toFixed(1)}%</strong>
          <span>Confiance</span>
        </div>
      </div>
      ${truthHtml}
      <div class="timing-strip">
        <span class="stat-chip">⚡ Total : <strong>${r.timing.total_ms} ms</strong></span>
        <span class="stat-chip">Prétraitement : <strong>${r.timing.preprocess_ms} ms</strong></span>
        <span class="stat-chip">Inférence IA : <strong>${r.timing.predict_ms} ms</strong></span>
      </div>
      ${playerHtml}
      <div class="topk-list">${topKHtml}</div>
    `;

    pushHistory(top.emoji, top.animal_fr, r.model_name, `${r.timing.total_ms} ms`);
  }

  function pushHistory(emoji, animalFr, modelName, timeStr) {
    historyItems.unshift({ emoji, animalFr, modelName, timeStr });
    if (historyItems.length > 10) historyItems.pop();
    historyPanel.classList.remove("hidden");
    historyList.innerHTML = historyItems
      .map(
        (h) => `
        <div class="history-item">
          <span>${h.emoji} <strong>${h.animalFr}</strong></span>
          <span class="h-meta">${h.modelName} · ${h.timeStr}</span>
        </div>
      `
      )
      .join("");
  }

  clearHistoryBtn.addEventListener("click", () => {
    historyItems.length = 0;
    historyList.innerHTML = "";
    historyPanel.classList.add("hidden");
  });

  // Initialisation
  loadModels();
})();
