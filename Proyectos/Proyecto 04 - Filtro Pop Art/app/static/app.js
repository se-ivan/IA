(() => {
  "use strict";

  // Ajustes fijos de generación (los mismos valores por defecto de la interfaz completa).
  const SETTINGS = {
    model: "flux2-klein-base-4b",
    lora_scale: 0.85,
    prompt:
      "popart_style, transform this photo into a vibrant retro comic pop art illustration with crisp black ink outlines, flat saturated primary colors and halftone dots, preserving the exact subject, face, pose and composition",
    ensure_trigger: true,
    steps: 20,
    guidance: 1.5,
    max_size: 512,
    quantize: 8,
    low_ram: true,
    seed: null,
  };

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

  const state = { imageData: null, loraPath: "", busy: false, jobId: null };

  function showMessage(text) {
    els.message.textContent = text || "";
    els.message.classList.toggle("hidden", !text);
  }

  function setBusy(busy) {
    state.busy = busy;
    els.generateBtn.disabled = busy || !state.imageData;
    els.loader.classList.toggle("hidden", !busy);
    if (!busy) els.loaderText.textContent = "Generando…";
  }

  async function loadLora() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      if (data.models?.length) {
        state.loraPath = data.models[0].relative_path;
        return;
      }
      // Sin adaptador en models/: extraer el último checkpoint del entrenamiento.
      const ckpt = data.checkpoints?.[0];
      if (ckpt) {
        const r = await fetch("/api/extract-checkpoint", {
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
    if (!/^image\/(png|jpeg|webp)$/.test(file.type) && !/\.(png|jpe?g|webp)$/i.test(file.name)) {
      showMessage("Elige una imagen PNG, JPG o WebP.");
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      showMessage("La imagen supera los 25 MB.");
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
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...SETTINGS,
          image_data: state.imageData,
          filename: "imagen.png",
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
      const res = await fetch(`/api/jobs/${encodeURIComponent(state.jobId)}`);
      const job = await res.json();
      if (!res.ok) throw new Error(job.error || "No se pudo consultar la generación.");
      if (job.progress != null) els.loaderText.textContent = `Generando… ${Math.round(job.progress)}%`;

      if (job.status === "completed") {
        els.outputImg.src = job.output_url;
        els.outputImg.classList.remove("hidden");
        setBusy(false);
      } else if (job.status === "failed" || job.status === "cancelled") {
        setBusy(false);
        showMessage(job.status === "failed" ? job.error || "Falló la generación." : "Generación cancelada.");
      } else {
        setTimeout(poll, 900);
      }
    } catch (err) {
      setBusy(false);
      showMessage(err.message);
    }
  }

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
