(() => {
  "use strict";

  const PRESETS = {
    comic:
      "popart_style, transform this photo into a vibrant retro comic pop art illustration with crisp black ink outlines, flat saturated primary colors and halftone dots, preserving the exact subject, face, pose and composition",
    wpap:
      "popart_style, transform this photo into a geometric WPAP pop art illustration built from sharp angular faceted planes of vivid cyan, magenta, yellow and orange, preserving the exact likeness, pose and composition",
    warhol:
      "popart_style, transform this photo into a high-contrast screenprint pop art poster with bold flat saturated color blocks and graphic shadows, preserving the exact subject and composition",
    faithful:
      "popart_style, apply a clean pop art filter to this photograph with bold graphic color contrast and crisp outlines while strictly keeping the original subject, proportions, expression and background layout",
  };

  const state = {
    status: null,
    selectedFile: null,
    selectedDataUrl: null,
    reusedInputFilename: null,
    currentOriginalUrl: null,
    currentResultUrl: null,
    currentMeta: null,
    viewMode: "compare",
    splitPercent: 50,
    activeJobId: null,
    pollTimer: null,
    busy: false,
    imageRequest: 0,
    history: [],
  };

  const els = {
    statusPill: document.getElementById("statusPill"),
    statusPillText: document.getElementById("statusPillText"),
    loraPill: document.getElementById("loraPill"),
    loraPillText: document.getElementById("loraPillText"),
    refreshBtn: document.getElementById("refreshBtn"),
    setupBanner: document.getElementById("setupBanner"),
    setupBannerTitle: document.getElementById("setupBannerTitle"),
    setupBannerText: document.getElementById("setupBannerText"),
    setupCommandPreview: document.getElementById("setupCommandPreview"),
    copySetupBtn: document.getElementById("copySetupBtn"),
    openDiagBtn: document.getElementById("openDiagBtn"),

    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    stageUploadBtn: document.getElementById("stageUploadBtn"),
    dropzoneEmpty: document.getElementById("dropzoneEmpty"),
    dropzonePreview: document.getElementById("dropzonePreview"),
    thumbImg: document.getElementById("thumbImg"),
    thumbName: document.getElementById("thumbName"),
    thumbInfo: document.getElementById("thumbInfo"),
    clearImageBtn: document.getElementById("clearImageBtn"),

    loraSelect: document.getElementById("loraSelect"),
    loraFileInput: document.getElementById("loraFileInput"),
    uploadLoraBtn: document.getElementById("uploadLoraBtn"),
    noLoraNotice: document.getElementById("noLoraNotice"),
    noLoraText: document.getElementById("noLoraText"),
    latestCheckpointBtn: document.getElementById("latestCheckpointBtn"),
    loraScaleGroup: document.getElementById("loraScaleGroup"),
    loraScale: document.getElementById("loraScale"),
    loraScaleVal: document.getElementById("loraScaleVal"),

    presetChips: document.getElementById("presetChips"),
    promptInput: document.getElementById("promptInput"),
    ensureTrigger: document.getElementById("ensureTrigger"),

    advancedSummaryTag: document.getElementById("advancedSummaryTag"),
    modelSelect: document.getElementById("modelSelect"),
    stepsInput: document.getElementById("stepsInput"),
    stepsVal: document.getElementById("stepsVal"),
    guidanceInput: document.getElementById("guidanceInput"),
    guidanceVal: document.getElementById("guidanceVal"),
    maxSizeSelect: document.getElementById("maxSizeSelect"),
    quantizeSelect: document.getElementById("quantizeSelect"),
    seedInput: document.getElementById("seedInput"),
    randomSeedBtn: document.getElementById("randomSeedBtn"),
    lowRamCheck: document.getElementById("lowRamCheck"),

    generateBtn: document.getElementById("generateBtn"),
    generateBtnLabel: document.getElementById("generateBtnLabel"),
    cancelBtn: document.getElementById("cancelBtn"),
    formError: document.getElementById("formError"),

    stageCanvas: document.getElementById("stageCanvas"),
    stageEmpty: document.getElementById("stageEmpty"),
    stageSingle: document.getElementById("stageSingle"),
    stageSingleImg: document.getElementById("stageSingleImg"),
    stageSingleBadge: document.getElementById("stageSingleBadge"),
    stageCompare: document.getElementById("stageCompare"),
    compareBox: document.getElementById("compareBox"),
    compareBefore: document.getElementById("compareBefore"),
    compareAfter: document.getElementById("compareAfter"),
    compareBeforeClip: document.getElementById("compareBeforeClip"),
    compareDivider: document.getElementById("compareDivider"),
    stageSide: document.getElementById("stageSide"),
    sideBefore: document.getElementById("sideBefore"),
    sideAfter: document.getElementById("sideAfter"),
    resultMeta: document.getElementById("resultMeta"),
    reuseSeedBtn: document.getElementById("reuseSeedBtn"),
    downloadBtn: document.getElementById("downloadBtn"),

    progressOverlay: document.getElementById("progressOverlay"),
    progressLabel: document.getElementById("progressLabel"),
    progressTimer: document.getElementById("progressTimer"),
    progressBar: document.getElementById("progressBar"),
    progressCommand: document.getElementById("progressCommand"),
    progressLogs: document.getElementById("progressLogs"),

    historyCount: document.getElementById("historyCount"),
    historyGrid: document.getElementById("historyGrid"),

    diagModal: document.getElementById("diagModal"),
    diagBody: document.getElementById("diagBody"),
    closeDiagBtn: document.getElementById("closeDiagBtn"),
    toast: document.getElementById("toast"),
  };

  let toastTimer = null;
  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 3200);
  }

  function setError(msg) {
    if (!msg) {
      els.formError.textContent = "";
      els.formError.classList.add("hidden");
      return;
    }
    els.formError.textContent = msg;
    els.formError.classList.remove("hidden");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function updateSummaryTag() {
    const q = els.quantizeSelect.value ? `Q${els.quantizeSelect.value}` : "FP";
    const size = els.maxSizeSelect.value === "0" ? "Orig" : `${els.maxSizeSelect.value}px`;
    els.advancedSummaryTag.textContent = `${els.stepsInput.value} pasos · ${q} · ${size}`;
  }

  function updateLoraControls() {
    const hasLora = Boolean(els.loraSelect.value);
    els.loraScaleGroup.style.opacity = hasLora ? "1" : "0.45";
    els.loraScale.disabled = !hasLora;
  }

  function applySplit(percent) {
    const clamped = Math.max(0, Math.min(100, percent));
    state.splitPercent = clamped;
    els.compareBeforeClip.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    els.compareDivider.style.left = `${clamped}%`;
    els.compareDivider.setAttribute("aria-valuenow", String(Math.round(clamped)));
  }

  function renderStage() {
    const hasOriginal = Boolean(state.currentOriginalUrl);
    const hasResult = Boolean(state.currentResultUrl);

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const view = btn.dataset.view;
      if (view === "original") btn.disabled = !hasOriginal;
      else if (view === "result") btn.disabled = !hasResult;
      else btn.disabled = !(hasOriginal && hasResult);
      btn.classList.toggle("active", view === state.viewMode);
    });

    els.stageEmpty.classList.add("hidden");
    els.stageSingle.classList.add("hidden");
    els.stageCompare.classList.add("hidden");
    els.stageSide.classList.add("hidden");

    if (!hasOriginal && !hasResult) {
      els.stageEmpty.classList.remove("hidden");
    } else if (hasOriginal && hasResult && state.viewMode === "compare") {
      els.compareBefore.src = state.currentOriginalUrl;
      els.compareAfter.src = state.currentResultUrl;
      applySplit(state.splitPercent);
      els.stageCompare.classList.remove("hidden");
    } else if (hasOriginal && hasResult && state.viewMode === "side") {
      els.sideBefore.src = state.currentOriginalUrl;
      els.sideAfter.src = state.currentResultUrl;
      els.stageSide.classList.remove("hidden");
    } else if (hasResult && (state.viewMode === "result" || !hasOriginal)) {
      els.stageSingleImg.src = state.currentResultUrl;
      els.stageSingleBadge.textContent = "Pop Art";
      els.stageSingleBadge.classList.add("badge-accent");
      els.stageSingle.classList.remove("hidden");
    } else if (hasOriginal) {
      els.stageSingleImg.src = state.currentOriginalUrl;
      els.stageSingleBadge.textContent = "Original";
      els.stageSingleBadge.classList.remove("badge-accent");
      els.stageSingle.classList.remove("hidden");
    }

    if (hasResult) {
      els.downloadBtn.href = state.currentResultUrl;
      const baseName = state.currentMeta?.id ? `popart_${state.currentMeta.id}.png` : "popart_resultado.png";
      els.downloadBtn.download = baseName;
      els.downloadBtn.classList.remove("hidden");
    } else {
      els.downloadBtn.classList.add("hidden");
    }

    if (state.currentMeta && state.currentMeta.seed != null) {
      els.reuseSeedBtn.classList.remove("hidden");
    } else {
      els.reuseSeedBtn.classList.add("hidden");
    }

    renderMetaStrip();
  }

  function renderMetaStrip() {
    const m = state.currentMeta;
    if (!m) {
      els.resultMeta.classList.add("hidden");
      els.resultMeta.innerHTML = "";
      return;
    }
    const tags = [
      `Modelo: ${m.model}`,
      m.lora_path ? `LoRA: ${m.lora_path} (${m.lora_scale})` : "Sin LoRA (base)",
      `Pasos: ${m.steps}`,
      `Guidance: ${m.guidance}`,
      `Semilla: ${m.seed}`,
    ];
    if (m.output_size) tags.push(`Salida: ${m.output_size[0]}×${m.output_size[1]}`);
    if (m.elapsed_seconds != null) tags.push(`Tiempo: ${m.elapsed_seconds}s`);

    els.resultMeta.innerHTML = tags.map((t) => `<span class="meta-tag">${escapeHtml(t)}</span>`).join("");
    els.resultMeta.classList.remove("hidden");
  }

  async function handleSelectedFile(file) {
    if (!file || state.busy) return;
    const request = ++state.imageRequest;
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)
        && !(file.type === "" && /\.(png|jpe?g|webp)$/i.test(file.name))) {
      setError("Elige una imagen PNG, JPG o WebP.");
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      setError("La imagen supera los 25 MB permitidos.");
      return;
    }
    setError(null);
    try {
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      const img = new Image();
      img.src = dataUrl;
      await img.decode();
      if (request !== state.imageRequest || state.busy) return;
      state.selectedFile = file;
      state.selectedDataUrl = dataUrl;
      state.reusedInputFilename = null;
      state.currentOriginalUrl = dataUrl;
      state.currentResultUrl = null;
      state.currentMeta = null;
      state.viewMode = "original";

      showThumbnail(dataUrl, file.name, `${img.naturalWidth}×${img.naturalHeight} · ${formatBytes(file.size)}`);
      renderStage();
    } catch {
      if (request === state.imageRequest) setError("No se pudo abrir la imagen. Elige otro archivo.");
    }
  }

  function showThumbnail(url, name, info) {
    els.thumbImg.src = url;
    els.thumbName.textContent = name;
    els.thumbInfo.textContent = info;
    els.dropzoneEmpty.classList.add("hidden");
    els.dropzonePreview.classList.remove("hidden");
    els.clearImageBtn.classList.remove("hidden");
  }

  function reuseInput(meta, url) {
    if (!meta?.input_filename || !url) return;
    state.imageRequest++;
    state.selectedFile = null;
    state.selectedDataUrl = null;
    state.reusedInputFilename = meta.input_filename;
    state.currentOriginalUrl = url;
    const info = meta.input_size ? meta.input_size.join("×") : "Imagen guardada";
    showThumbnail(url, meta.original_filename || meta.input_filename, info);
  }

  function clearSelectedImage() {
    if (state.busy) return;
    state.imageRequest++;
    state.selectedFile = null;
    state.selectedDataUrl = null;
    state.reusedInputFilename = null;
    state.currentOriginalUrl = null;
    state.currentResultUrl = null;
    state.currentMeta = null;
    els.fileInput.value = "";
    els.dropzoneEmpty.classList.remove("hidden");
    els.dropzonePreview.classList.add("hidden");
    els.clearImageBtn.classList.add("hidden");
    renderStage();
  }

  async function fetchStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error("No se pudo comprobar MFLUX.");
      const data = await res.json();
      state.status = data;
      renderStatus(data);
      if (data.active_job && ["queued", "running"].includes(data.active_job.status)) {
        attachToJob(data.active_job);
      }
    } catch (err) {
      state.status = null;
      els.statusPill.className = "status-pill status-warn";
      els.statusPillText.textContent = "Sin conexión al servidor";
    }
  }

  function renderStatus(data) {
    if (data.mflux_available) {
      els.statusPill.className = "status-pill status-ok";
      els.statusPillText.textContent = "MFLUX listo";
      els.setupBanner.classList.add("hidden");
    } else {
      els.statusPill.className = "status-pill status-warn";
      els.statusPillText.textContent = data.mflux_bin ? "MFLUX no disponible" : "Falta instalar MFLUX";
      els.setupBannerTitle.textContent = els.statusPillText.textContent;
      els.setupBannerText.textContent = data.mflux_error || "Comprueba el entorno en Diagnóstico.";
      els.setupCommandPreview.textContent = data.setup_command || "./scripts/setup_macos.sh";
      els.setupCommandPreview.classList.toggle("hidden", Boolean(data.mflux_bin));
      els.copySetupBtn.classList.toggle("hidden", Boolean(data.mflux_bin));
      els.setupBanner.classList.remove("hidden");
    }

    const models = data.models || [];
    els.loraPillText.textContent =
      models.length === 1 ? "1 LoRA lista" : `${models.length} LoRAs en models/`;

    const prevValue = els.loraSelect.value;
    els.loraSelect.innerHTML = `<option value="">Sin LoRA (solo modelo base)</option>`;
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.relative_path;
      opt.textContent = `${m.filename} (${m.size_mb} MB)`;
      els.loraSelect.appendChild(opt);
    });

    if (prevValue && models.some((m) => m.relative_path === prevValue)) {
      els.loraSelect.value = prevValue;
    } else if (models.length > 0 && !els.loraSelect.dataset.changed) {
      els.loraSelect.value = models[0].relative_path;
    }

    const latestCheckpoint = data.checkpoints?.[0];
    els.noLoraText.textContent = latestCheckpoint
      ? "Hay un entrenamiento guardado que puedes aplicar a tu foto."
      : "Puedes generar con FLUX.2 o cargar un adaptador.";
    els.latestCheckpointBtn.classList.toggle("hidden", !latestCheckpoint);
    els.noLoraNotice.classList.toggle("hidden", models.length > 0);
    updateLoraControls();
    renderDiagnostics(data);
  }

  function renderDiagnostics(data) {
    const ds = data.dataset || {};
    const cfg = ds.train_config || {};
    const checkpoints = data.checkpoints || [];
    const models = data.models || [];

    const ckptHtml = checkpoints.length
      ? checkpoints
          .map(
            (c) => `
            <div class="checkpoint-item">
              <div>
                <strong>${escapeHtml(c.relative_path)}</strong>
                <div class="muted-text">${c.size_mb} MB · ${escapeHtml(c.adapters.join(", "))}</div>
              </div>
              <button class="btn-secondary btn-sm extract-ckpt-btn" type="button" data-zip="${escapeHtml(c.relative_path)}" data-member="${escapeHtml(c.adapters[0])}">
                Extraer a models/
              </button>
            </div>`
          )
          .join("")
      : `<p class="muted-text">No hay checkpoints <code>.zip</code> todavía en <code>runs/</code>. Cuando entrenes con <code>./scripts/run_train.sh</code> aparecerán aquí para extraer el adaptador en un clic.</p>`;

    const modelsHtml = models.length
      ? models.map((m) => `<div>• <code>models/${escapeHtml(m.relative_path)}</code> (${m.size_mb} MB)</div>`).join("")
      : `<p class="muted-text">Aún no hay archivos <code>.safetensors</code> en <code>models/</code>.</p>`;

    els.diagBody.innerHTML = `
      <div class="diag-section">
        <h3>Runtime MFLUX</h3>
        <dl class="diag-kv">
          <dt>Estado</dt>
          <dd>${data.mflux_available ? "Listo para generar" : escapeHtml(data.mflux_error || "No disponible")}</dd>
          <dt>Binario</dt>
          <dd><code>${escapeHtml(data.mflux_bin || "No encontrado")}</code></dd>
          <dt>Formato flag LoRA</dt>
          <dd><code>${escapeHtml(data.lora_flag_style)}</code></dd>
          <dt>Comando instalación</dt>
          <dd><code>${escapeHtml(data.setup_command)}</code></dd>
          <dt>Comando entrenamiento</dt>
          <dd><code>${escapeHtml(data.train_command)}</code></dd>
        </dl>
      </div>

      <div class="diag-section">
        <h3>Dataset y configuración</h3>
        <dl class="diag-kv">
          <dt>Train</dt>
          <dd>${ds.train_images ?? 0} imágenes / ${ds.train_captions ?? 0} captions</dd>
          <dt>Validación</dt>
          <dd>${ds.validation_images ?? 0} imágenes / ${ds.validation_captions ?? 0} captions</dd>
          <dt>Token activador</dt>
          <dd><code>${escapeHtml(ds.trigger_token || "popart_style")}</code></dd>
          <dt>Receta actual</dt>
          <dd>${escapeHtml(cfg.model || "flux2-klein-base-4b")} · ${cfg.num_epochs ?? "?"} épocas · ${cfg.max_resolution ?? "?"} px · Q${cfg.quantize ?? "?"}</dd>
        </dl>
      </div>

      <div class="diag-section">
        <h3>Adaptadores en models/</h3>
        ${modelsHtml}
      </div>

      <div class="diag-section">
        <h3>Checkpoints detectados en runs/</h3>
        ${ckptHtml}
      </div>
    `;

    els.diagBody.querySelectorAll(".extract-ckpt-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        btn.textContent = "Extrayendo...";
        try {
          await selectCheckpoint(btn.dataset.zip, btn.dataset.member);
        } catch (err) {
          showToast(err.message);
          btn.disabled = false;
          btn.textContent = "Extraer a models/";
        }
      });
    });
  }

  async function selectCheckpoint(checkpointPath, adapterMember) {
    const res = await fetch("/api/extract-checkpoint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ checkpoint_path: checkpointPath, adapter_member: adapterMember }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "No se pudo cargar el entrenamiento.");
    await fetchStatus();
    els.loraSelect.value = data.extracted;
    updateLoraControls();
    showToast("Adaptador del entrenamiento seleccionado.");
  }

  async function fetchHistory() {
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      state.history = data.items || [];
      renderHistory();
    } catch {
      // Silencioso en fallo transitorio
    }
  }

  function renderHistory() {
    const items = state.history;
    els.historyCount.textContent = `${items.length} ${items.length === 1 ? "guardada" : "guardadas"}`;
    if (!items.length) {
      els.historyGrid.innerHTML = `<p class="history-empty">Las imágenes generadas en <code>outputs/generations/</code> aparecerán aquí para comparar checkpoints y parámetros.</p>`;
      return;
    }

    els.historyGrid.innerHTML = items
      .map(
        (item) => `
      <article class="history-card" data-id="${escapeHtml(item.id)}">
        <img src="${escapeHtml(item.output_url)}" alt="Resultado Pop Art" loading="lazy" />
        <div class="history-card-body">
          <span class="history-lora" title="${escapeHtml(item.lora_path || "Modelo base")}">
            ${escapeHtml(item.lora_path || "Sin LoRA (base)")}
          </span>
          <span class="history-meta">
            ${item.lora_scale != null ? `scale ${item.lora_scale} · ` : ""}${item.steps} pasos · seed ${item.seed}
          </span>
          <div class="history-actions">
            <button type="button" class="btn-link load-params-btn" data-id="${escapeHtml(item.id)}">Cargar ajustes</button>
            <button type="button" class="btn-link delete-hist-btn" data-id="${escapeHtml(item.id)}" style="color: var(--red)">Borrar</button>
          </div>
        </div>
      </article>`
      )
      .join("");

    els.historyGrid.querySelectorAll(".history-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (state.busy || e.target.closest("button")) return;
        const item = items.find((x) => x.id === card.dataset.id);
        if (!item) return;
        state.currentOriginalUrl = item.input_url || null;
        state.currentResultUrl = item.output_url;
        state.currentMeta = item;
        state.viewMode = item.input_url ? "compare" : "result";
        renderStage();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });

    els.historyGrid.querySelectorAll(".load-params-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.busy) return;
        const item = items.find((x) => x.id === btn.dataset.id);
        if (!item) return;
        if (item.prompt) els.promptInput.value = item.prompt;
        if (item.model && [...els.modelSelect.options].some((o) => o.value === item.model)) {
          els.modelSelect.value = item.model;
        }
        if (item.lora_path && [...els.loraSelect.options].some((o) => o.value === item.lora_path)) {
          els.loraSelect.value = item.lora_path;
        } else {
          els.loraSelect.value = "";
        }
        if (item.lora_scale != null) {
          els.loraScale.value = item.lora_scale;
          els.loraScaleVal.textContent = Number(item.lora_scale).toFixed(2);
        }
        if (item.steps != null) {
          els.stepsInput.value = item.steps;
          els.stepsVal.textContent = String(item.steps);
        }
        if (item.guidance != null) {
          els.guidanceInput.value = item.guidance;
          els.guidanceVal.textContent = Number(item.guidance).toFixed(1);
        }
        if (item.seed != null) els.seedInput.value = String(item.seed);
        if ([...els.maxSizeSelect.options].some((option) => option.value === String(item.max_size))) {
          els.maxSizeSelect.value = String(item.max_size);
        }
        els.quantizeSelect.value = item.quantize ?? "";
        els.lowRamCheck.checked = item.low_ram ?? true;
        els.guidanceInput.disabled = els.modelSelect.value === "flux2-klein-4b";
        reuseInput(item, item.input_url);
        state.currentResultUrl = item.output_url;
        state.currentMeta = item;
        state.viewMode = item.input_url ? "compare" : "result";
        renderStage();
        updateLoraControls();
        updateSummaryTag();
        showToast("Parámetros cargados en el panel.");
      });
    });

    els.historyGrid.querySelectorAll(".delete-hist-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.id;
        try {
          const res = await fetch(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" });
          if (!res.ok) throw new Error("No se pudo borrar.");
          if (state.currentMeta && state.currentMeta.id === id) {
            state.currentResultUrl = null;
            state.currentMeta = null;
            state.viewMode = state.currentOriginalUrl ? "original" : "compare";
            renderStage();
          }
          await fetchHistory();
          showToast("Generación eliminada.");
        } catch (err) {
          showToast(err.message);
        }
      });
    });
  }

  function setRunningUI(isRunning) {
    state.busy = isRunning;
    els.generateBtn.disabled = isRunning;
    els.generateBtnLabel.textContent = isRunning ? "Generación en curso…" : "Generar estilo Pop Art";
    els.cancelBtn.disabled = isRunning && !state.activeJobId;
    els.fileInput.disabled = isRunning;
    els.clearImageBtn.disabled = isRunning;
    els.stageUploadBtn.disabled = isRunning;
    els.progressOverlay.classList.toggle("hidden", !isRunning);
  }

  function updateProgressView(job) {
    const label = job.progress_label || "Procesando...";
    if (els.progressLabel.textContent !== label) els.progressLabel.textContent = label;
    els.progressTimer.textContent = `${Number(job.elapsed_seconds || 0).toFixed(1)} s`;
    els.progressCommand.textContent = job.command || "";
    els.progressLogs.textContent = (job.logs || []).join("\n") || "Esperando salida de MFLUX...";
    els.progressLogs.scrollTop = els.progressLogs.scrollHeight;

    if (job.progress != null) {
      els.progressBar.classList.remove("indeterminate");
      els.progressBar.style.width = `${Math.max(4, Math.min(100, job.progress))}%`;
    } else {
      els.progressBar.classList.add("indeterminate");
      els.progressBar.style.width = "35%";
    }
  }

  function attachToJob(job) {
    state.activeJobId = job.job_id;
    setRunningUI(true);
    updateProgressView(job);
    reuseInput(job.metadata, job.input_url);
    renderStage();
    clearTimeout(state.pollTimer);
    state.pollTimer = setTimeout(pollJob, 900);
  }

  async function pollJob() {
    const jobId = state.activeJobId;
    if (!jobId) return;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (!res.ok) throw new Error("No se pudo consultar el estado del trabajo.");
      const job = await res.json();
      if (state.activeJobId !== jobId) return;
      updateProgressView(job);

      if (job.status === "completed") {
        state.activeJobId = null;
        setRunningUI(false);
        state.currentOriginalUrl = job.input_url || state.currentOriginalUrl;
        state.currentResultUrl = job.output_url;
        state.currentMeta = job.metadata;
        state.viewMode = "compare";
        state.splitPercent = 50;
        renderStage();
        fetchHistory();
        showToast("¡Imagen Pop Art generada!");
      } else if (job.status === "failed" || job.status === "cancelled") {
        state.activeJobId = null;
        setRunningUI(false);
        if (job.status === "failed") {
          setError(job.error || "Falló la generación.");
        } else {
          showToast("Generación cancelada.");
        }
      } else {
        clearTimeout(state.pollTimer);
        state.pollTimer = setTimeout(pollJob, 900);
      }
    } catch (err) {
      if (state.activeJobId !== jobId) return;
      state.activeJobId = null;
      setRunningUI(false);
      setError(err.message);
    }
  }

  async function startGeneration() {
    if (state.busy) return;
    setError(null);
    if (!state.selectedDataUrl && !state.reusedInputFilename) {
      setError("Primero sube una imagen de entrada.");
      return;
    }
    if (state.status && !state.status.mflux_available) {
      setError(state.status.mflux_error || "Comprueba el entorno de MFLUX.");
      return;
    }

    const payload = {
      image_data: state.selectedDataUrl || "",
      input_filename: state.reusedInputFilename || "",
      filename: state.selectedFile ? state.selectedFile.name : state.reusedInputFilename || "imagen.png",
      model: els.modelSelect.value,
      lora_path: els.loraSelect.value,
      lora_scale: Number(els.loraScale.value),
      prompt: els.promptInput.value.trim(),
      ensure_trigger: els.ensureTrigger.checked,
      steps: Number(els.stepsInput.value),
      guidance: Number(els.guidanceInput.value),
      max_size: Number(els.maxSizeSelect.value),
      quantize: els.quantizeSelect.value || null,
      low_ram: els.lowRamCheck.checked,
      seed: els.seedInput.value !== "" ? Number(els.seedInput.value) : null,
    };

    try {
      setRunningUI(true);
      updateProgressView({ progress_label: "Enviando imagen a MFLUX…" });
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        if (data.active_job_id) {
          await fetchStatus();
          if (state.activeJobId) return;
        }
        setRunningUI(false);
        setError(data.error || "No se pudo iniciar la generación.");
        if (data.code === "MFLUX_NOT_INSTALLED") {
          els.diagModal.showModal();
        }
        return;
      }
      attachToJob(data);
      if (matchMedia("(max-width: 980px)").matches) {
        els.stageCanvas.scrollIntoView({ block: "center" });
      }
    } catch (err) {
      setRunningUI(false);
      setError(`Error de red: ${err.message}`);
    }
  }

  async function uploadLoraFile(file) {
    if (!file) return;
    if (!file.name.endsWith(".safetensors")) {
      setError("El adaptador debe tener extensión .safetensors.");
      return;
    }
    setError(null);
    showToast(`Subiendo ${file.name}...`);
    try {
      const res = await fetch("/api/loras/upload", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name),
        },
        body: file,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Error subiendo adaptador.");
      await fetchStatus();
      if (data.uploaded) {
        els.loraSelect.value = data.uploaded;
        updateLoraControls();
      }
      showToast(`LoRA cargada en models/${data.uploaded}`);
    } catch (err) {
      setError(err.message);
    } finally {
      els.loraFileInput.value = "";
    }
  }

  function setupDragAndDrop(targetEl) {
    ["dragenter", "dragover"].forEach((evt) => {
      targetEl.addEventListener(evt, (e) => {
        e.preventDefault();
        targetEl.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      targetEl.addEventListener(evt, (e) => {
        e.preventDefault();
        targetEl.classList.remove("dragover");
      });
    });
    targetEl.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) handleSelectedFile(file);
    });
  }

  function setupCompareSlider() {
    let dragging = false;
    const updateFromClientX = (clientX) => {
      const rect = els.compareBox.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      applySplit(pct);
    };

    els.compareBox.addEventListener("pointerdown", (e) => {
      dragging = true;
      els.compareBox.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });
    els.compareBox.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });
    ["pointerup", "pointercancel"].forEach((evt) => {
      els.compareBox.addEventListener(evt, () => {
        dragging = false;
      });
    });

    els.compareDivider.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        applySplit(state.splitPercent - 5);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        applySplit(state.splitPercent + 5);
      }
    });
  }

  function initEvents() {
    els.promptInput.value = PRESETS.comic;

    els.dropzone.addEventListener("click", (e) => {
      if (e.target !== els.fileInput) els.fileInput.click();
    });
    els.stageUploadBtn.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener("change", (e) => {
      handleSelectedFile(e.target.files?.[0]);
      e.target.value = "";
    });
    els.clearImageBtn.addEventListener("click", clearSelectedImage);
    setupDragAndDrop(els.dropzone);
    setupDragAndDrop(els.stageCanvas);

    // Permitir pegar imagen desde portapapeles (Cmd+V)
    document.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) handleSelectedFile(file);
          break;
        }
      }
    });

    els.uploadLoraBtn.addEventListener("click", () => els.loraFileInput.click());
    els.loraFileInput.addEventListener("change", (e) => uploadLoraFile(e.target.files?.[0]));
    els.loraSelect.addEventListener("change", () => {
      els.loraSelect.dataset.changed = "true";
      updateLoraControls();
    });
    els.latestCheckpointBtn.addEventListener("click", async () => {
      const checkpoint = state.status?.checkpoints?.[0];
      if (!checkpoint) return;
      els.latestCheckpointBtn.disabled = true;
      setError(null);
      try {
        await selectCheckpoint(checkpoint.relative_path, checkpoint.adapters[0]);
      } catch (err) {
        setError(err.message);
      } finally {
        els.latestCheckpointBtn.disabled = false;
      }
    });

    els.loraScale.addEventListener("input", () => {
      els.loraScaleVal.textContent = Number(els.loraScale.value).toFixed(2);
    });
    els.stepsInput.addEventListener("input", () => {
      els.stepsVal.textContent = els.stepsInput.value;
      updateSummaryTag();
    });
    els.guidanceInput.addEventListener("input", () => {
      els.guidanceVal.textContent = Number(els.guidanceInput.value).toFixed(1);
    });
    els.maxSizeSelect.addEventListener("change", updateSummaryTag);
    els.quantizeSelect.addEventListener("change", updateSummaryTag);

    els.modelSelect.addEventListener("change", () => {
      const distilled = els.modelSelect.value === "flux2-klein-4b";
      els.stepsInput.value = distilled ? "4" : "20";
      els.stepsVal.textContent = els.stepsInput.value;
      els.guidanceInput.value = distilled ? "1.0" : "1.5";
      els.guidanceInput.disabled = distilled;
      els.guidanceVal.textContent = Number(els.guidanceInput.value).toFixed(1);
      updateSummaryTag();
    });

    els.presetChips.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        els.presetChips.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        const key = chip.dataset.preset;
        if (PRESETS[key]) els.promptInput.value = PRESETS[key];
      });
    });

    els.randomSeedBtn.addEventListener("click", () => {
      els.seedInput.value = String(Math.floor(Math.random() * 2147483646) + 1);
    });

    els.reuseSeedBtn.addEventListener("click", () => {
      if (state.currentMeta?.seed != null) {
        els.seedInput.value = String(state.currentMeta.seed);
        showToast(`Semilla ${state.currentMeta.seed} copiada a los ajustes.`);
      }
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.viewMode = btn.dataset.view;
        renderStage();
      });
    });

    els.generateBtn.addEventListener("click", startGeneration);
    els.cancelBtn.addEventListener("click", async () => {
      if (!state.activeJobId) return;
      els.cancelBtn.disabled = true;
      try {
        const response = await fetch(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
        if (!response.ok) throw new Error("No se pudo cancelar la generación.");
        showToast("Cancelando generación…");
      } catch (err) {
        els.cancelBtn.disabled = false;
        showToast(err.message);
      }
    });

    els.refreshBtn.addEventListener("click", async () => {
      await Promise.all([fetchStatus(), fetchHistory()]);
      showToast("Estado y modelos actualizados.");
    });

    [els.statusPill, els.loraPill, els.openDiagBtn].forEach((btn) => {
      btn.addEventListener("click", () => els.diagModal.showModal());
    });
    els.closeDiagBtn.addEventListener("click", () => els.diagModal.close());
    els.diagModal.addEventListener("click", (e) => {
      if (e.target === els.diagModal) els.diagModal.close();
    });

    els.copySetupBtn.addEventListener("click", async () => {
      const cmd = els.setupCommandPreview.textContent;
      try {
        await navigator.clipboard.writeText(cmd);
        showToast("Comando copiado al portapapeles.");
      } catch {
        showToast(cmd);
      }
    });

    setupCompareSlider();
    updateSummaryTag();
    renderStage();
  }

  initEvents();
  fetchStatus();
  fetchHistory();
})();
