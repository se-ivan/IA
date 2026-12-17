(() => {
  "use strict";

  // ===========================================================================
  // === PARÁMETROS DE GENERACIÓN (se envían tal cual a /api/generate) ===
  // ===========================================================================
  const SETTINGS = {
    // Modelo base de FLUX.2 Klein; es el mismo sobre el que se entrenó la LoRA chibi.
    model: "flux2-klein-base-4b",
    // Intensidad de la LoRA (0 = sin estilo, 1 = estilo completo, >1 = exagerado).
    lora_scale: 0.85,
    // Instrucción de edición; "chibi_style" es la palabra clave que activa la LoRA.
    prompt:
      "chibi_style, transform this photo into a cute chibi anime illustration with oversized head, large expressive glossy eyes, compact stylized body, clean dark outlines and vibrant cel-shaded colors, preserving the subject's identity, hair, outfit, pose and main objects",
    // Si falta "chibi_style" en el prompt, el servidor lo agrega al inicio.
    ensure_trigger: true,
    // Pasos de difusión: más pasos = más detalle pero más lento (~1.6 s por paso).
    steps: 12,
    // Fuerza del prompt; 1.0 hace una sola pasada por paso (más rápido), >1 hace dos.
    guidance: 1.0,
    // Lado más largo de la imagen de salida en píxeles (se reescala la entrada).
    max_size: 512,
    // Cuantización de los pesos (8 bits): menos memoria y más velocidad, mínima pérdida.
    quantize: 8,
    // Modo de poca RAM: libera memoria entre etapas, un poco más lento pero más estable.
    low_ram: true,
    // Semilla aleatoria; null = una distinta cada vez, un número fijo repite el resultado.
    seed: null,
  };

  // ===========================================================================
  // === LÍMITES Y CONSTANTES DE LA INTERFAZ ===
  // ===========================================================================
  const BYTES_PER_MB = 1024 * 1024;
  const MAX_IMAGE_MB = 25; // Debe coincidir con MAX_IMAGE_MB de app/server.py
  const MAX_IMAGE_BYTES = MAX_IMAGE_MB * BYTES_PER_MB;
  const ALLOWED_MIME_TYPES = /^image\/(png|jpeg|webp)$/; // Tipos de imagen aceptados
  const ALLOWED_EXTENSIONS = /\.(png|jpe?g|webp)$/i;      // Respaldo si el navegador no da el tipo
  const UPLOAD_FILENAME = "imagen.png";                    // Nombre con el que se envía la imagen
  const POLL_INTERVAL_MS = 900;                            // Cada cuánto se consulta el progreso
  const LOADING_TEXT = "Generando…";

  // ===========================================================================
  // === ENDPOINTS DEL SERVIDOR ===
  // ===========================================================================
  const API_STATUS_URL = "/api/status";
  const API_EXTRACT_CHECKPOINT_URL = "/api/extract-checkpoint";
  const API_GENERATE_URL = "/api/generate";
  const API_JOB_URL = (jobId) => `/api/jobs/${encodeURIComponent(jobId)}`;

  // ===========================================================================
  // === ELEMENTOS DE LA PÁGINA Y ESTADO ===
  // ===========================================================================

  const $ = (id) => document.getElementById(id);
  const els = {
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    inputImg: $("inputImg"),
    dropHint: $("dropHint"),
    generateBtn: $("generateBtn"),
    outputImg: $("outputImg"),
    loader: $("loader"),
    loaderText: $("loaderText"),
    message: $("message"),
  };

  const state = {
    imageData: null, // Imagen elegida como data URL (base64)
    loraPath: "",    // Adaptador LoRA dentro de models/ ("" = sin LoRA)
    busy: false,     // true mientras hay una generación en curso
    jobId: null,     // ID del trabajo que se está consultando
  };

  // ===========================================================================
  // === FUNCIONES ===
  // ===========================================================================

  function showMessage(text) {
    els.message.textContent = text || "";
    els.message.classList.toggle("hidden", !text);
  }

  function setBusy(busy) {
    state.busy = busy;
    els.generateBtn.disabled = busy || !state.imageData;
    els.loader.classList.toggle("hidden", !busy);
    if (!busy) els.loaderText.textContent = LOADING_TEXT;
  }

  // Elige la LoRA: la primera de models/ o, si no hay, la extrae del último checkpoint.
  async function loadLora() {
    try {
      const res = await fetch(API_STATUS_URL);
      const data = await res.json();
      if (data.models?.length) {
        state.loraPath = data.models[0].relative_path;
        return;
      }
      // Sin adaptador en models/: extraer el último checkpoint del entrenamiento.
      const ckpt = data.checkpoints?.[0];
      if (ckpt) {
        const r = await fetch(API_EXTRACT_CHECKPOINT_URL, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ checkpoint_path: ckpt.relative_path, adapter_member: ckpt.adapters[0] }),
        });
        const d = await r.json();
        if (r.ok) state.loraPath = d.extracted;
      }
    } catch {
      // Si falla, se genera con el modelo base.
    }
  }

  function selectFile(file) {
    if (!file || state.busy) return;
    if (!ALLOWED_MIME_TYPES.test(file.type) && !ALLOWED_EXTENSIONS.test(file.name)) {
      showMessage("Elige una imagen PNG, JPG o WebP.");
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      showMessage(`La imagen supera los ${MAX_IMAGE_MB} MB.`);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      state.imageData = reader.result;
      els.inputImg.src = reader.result;
      els.inputImg.classList.remove("hidden");
      els.dropHint.classList.add("hidden");
      els.outputImg.classList.add("hidden");
      els.outputImg.removeAttribute("src");
      showMessage("");
      els.generateBtn.disabled = false;
    };
    reader.onerror = () => showMessage("No se pudo abrir la imagen.");
    reader.readAsDataURL(file);
  }

  async function generate() {
    if (state.busy || !state.imageData) return;
    showMessage("");
    setBusy(true);
    try {
      await loraReady;
      const res = await fetch(API_GENERATE_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...SETTINGS,
          image_data: state.imageData,
          filename: UPLOAD_FILENAME,
          lora_path: state.loraPath,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        if (data.active_job_id) {
          state.jobId = data.active_job_id;
          return poll();
        }
        throw new Error(data.error || "No se pudo iniciar la generación.");
      }
      state.jobId = data.job_id;
      poll();
    } catch (err) {
      setBusy(false);
      showMessage(err.message);
    }
  }

  async function poll() {
    try {
      const res = await fetch(API_JOB_URL(state.jobId));
      const job = await res.json();
      if (!res.ok) throw new Error(job.error || "No se pudo consultar la generación.");
      if (job.progress != null) els.loaderText.textContent = `${LOADING_TEXT} ${Math.round(job.progress)}%`;

      if (job.status === "completed") {
        els.outputImg.src = job.output_url;
        els.outputImg.classList.remove("hidden");
        setBusy(false);
      } else if (job.status === "failed") {
        setBusy(false);
        showMessage(job.error || "Falló la generación.");
      } else {
        setTimeout(poll, POLL_INTERVAL_MS);
      }
    } catch (err) {
      setBusy(false);
      showMessage(err.message);
    }
  }

  // ===========================================================================
  // === EVENTOS ===
  // ===========================================================================
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", (e) => {
    selectFile(e.target.files?.[0]);
    e.target.value = "";
  });
  ["dragenter", "dragover"].forEach((evt) =>
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
    })
  );
  els.dropzone.addEventListener("drop", (e) => selectFile(e.dataTransfer?.files?.[0]));
  els.generateBtn.addEventListener("click", generate);

  const loraReady = loadLora();
})();
