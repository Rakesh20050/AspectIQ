/*
 * AspectIQ custom Streamlit component: live voice-to-text input.
 *
 * Behaviour notes:
 * - Groq Whisper is NOT streaming; we approximate live typing by restarting
 *   MediaRecorder every ~2.5s and transcribing each standalone chunk, appending
 *   text as each response arrives. (Chunks after the first in a single
 *   MediaRecorder session are not standalone webm files, so restart-per-chunk
 *   is required.)
 * - Web Speech API is natively streaming (interimResults=true) and yields the
 *   "typed as spoken" UX when Groq is unavailable or fails.
 */

(function () {
  const CHUNK_MS = 2500;
  const MIN_AUDIO_BYTES = 1000;

  const textBtn = document.querySelector('[data-aiq-tab="text"]');
  const voiceBtn = document.querySelector('[data-aiq-tab="voice"]');
  const statusEl = document.querySelector("[data-aiq-voice-status]");
  const tabsEl = document.querySelector(".aiq-input-tabs");

  const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition || null;

  // Component args received from Python via streamlit:render
  let groqAvailable = false;
  let forceWebSpeech = false;
  let existingText = "";

  // Runtime state
  let eventSeq = 0;
  let sessionSeq = 0;
  let activeSessionId = "";
  let activeMode = "none"; // "none" | "groq" | "web_speech"
  let isListening = false;
  let initialFocusDone = false;

  // Groq MediaRecorder state
  let mediaStream = null;
  let mediaRecorder = null;
  let chunkTimer = null;
  let groqChunkMime = "audio/webm";
  let groqStopping = false;

  // Web Speech state
  let recognition = null;
  let manualStop = false;
  let webSpeechError = "";

  // Parent analyze button listener reference
  let parentPointerHandler = null;

  function postToStreamlit(type, payload) {
    window.parent.postMessage(
      Object.assign({ isStreamlitMessage: true, type: type }, payload || {}),
      "*"
    );
  }

  function setFrameHeight() {
    const height = tabsEl
      ? Math.ceil(tabsEl.getBoundingClientRect().height)
      : 44;
    postToStreamlit("streamlit:setFrameHeight", { height: Math.max(height, 42) });
  }

  function setComponentValue(value) {
    postToStreamlit("streamlit:setComponentValue", { value: value });
  }

  function nextEventId() {
    eventSeq += 1;
    return `${Date.now()}-${eventSeq}`;
  }

  function nextSessionId() {
    sessionSeq += 1;
    return `s-${Date.now()}-${sessionSeq}`;
  }

  function setStatus(message, kind) {
    if (!statusEl) return;
    statusEl.textContent = message || "";
    statusEl.classList.toggle("is-listening", kind === "listening");
    statusEl.classList.toggle("is-error", kind === "error");
    setFrameHeight();
  }

  function setActiveTabUI(mode, listening) {
    const isText = mode === "text";
    if (textBtn) {
      textBtn.classList.toggle("aiq-input-tab-pill--active", isText);
      textBtn.setAttribute("aria-selected", String(isText));
    }
    if (voiceBtn) {
      voiceBtn.classList.toggle("aiq-input-tab-pill--active", !isText);
      voiceBtn.setAttribute("aria-selected", String(!isText));
      voiceBtn.classList.toggle(
        "aiq-input-tab-pill--listening",
        !isText && Boolean(listening)
      );
    }
  }

  function findParentTextarea() {
    try {
      const doc = window.parent.document;
      return (
        doc.querySelector('[class*="st-key-aiq_white_dash_input"] textarea') ||
        doc.querySelector('textarea[aria-label="Enter customer review"]')
      );
    } catch (_) {
      return null;
    }
  }

  function focusParentTextareaAtEnd() {
    const textarea = findParentTextarea();
    if (!textarea) return false;
    try {
      textarea.focus({ preventScroll: true });
      const len = textarea.value.length;
      textarea.setSelectionRange(len, len);
      return true;
    } catch (_) {
      return false;
    }
  }

  function attachParentAnalyzeGuard() {
    try {
      const doc = window.parent.document;
      if (parentPointerHandler) return;
      parentPointerHandler = function (event) {
        if (!isListening) return;
        const target = event.target;
        if (
          target &&
          target.closest &&
          target.closest('[class*="st-key-aiq_analyze_single_btn"]')
        ) {
          stopActiveVoice({ switchToText: true, abortWebSpeech: false });
        }
      };
      doc.addEventListener("pointerdown", parentPointerHandler, true);
    } catch (_) {
      // Cross-origin frame access not permitted; ignore cleanly.
    }
  }

  function detachParentAnalyzeGuard() {
    if (!parentPointerHandler) return;
    try {
      window.parent.document.removeEventListener(
        "pointerdown",
        parentPointerHandler,
        true
      );
    } catch (_) {}
    parentPointerHandler = null;
  }

  function pickMimeType() {
    if (!window.MediaRecorder || typeof window.MediaRecorder.isTypeSupported !== "function") {
      return "";
    }
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    for (let i = 0; i < candidates.length; i += 1) {
      if (window.MediaRecorder.isTypeSupported(candidates[i])) {
        return candidates[i];
      }
    }
    return "";
  }

  function filenameForMime(mime) {
    const lower = (mime || "").toLowerCase();
    if (lower.includes("ogg")) return "audio.ogg";
    if (lower.includes("mp4")) return "audio.mp4";
    return "audio.webm";
  }

  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        const result = String(reader.result || "");
        const idx = result.indexOf(",");
        resolve(idx >= 0 ? result.slice(idx + 1) : result);
      };
      reader.onerror = () => reject(reader.error || new Error("Failed to read audio chunk"));
      reader.readAsDataURL(blob);
    });
  }

  function releaseMediaStream() {
    if (mediaStream) {
      try {
        mediaStream.getTracks().forEach((track) => track.stop());
      } catch (_) {}
      mediaStream = null;
    }
  }

  function clearChunkTimer() {
    if (chunkTimer !== null) {
      window.clearTimeout(chunkTimer);
      chunkTimer = null;
    }
  }

  function finishGroqStop(switchToText, statusMsg, statusKind) {
    clearChunkTimer();
    mediaRecorder = null;
    releaseMediaStream();
    groqStopping = false;
    activeMode = "none";
    isListening = false;
    if (switchToText) {
      setActiveTabUI("text", false);
      setStatus(statusMsg || "", statusKind || "");
      window.setTimeout(focusParentTextareaAtEnd, 0);
    }
  }

  function startGroqRecorderSlice(sessionId) {
    if (!mediaStream || !isListening || activeMode !== "groq" || groqStopping) {
      return;
    }

    const chunks = [];
    let rec;
    try {
      rec = groqChunkMime
        ? new MediaRecorder(mediaStream, { mimeType: groqChunkMime })
        : new MediaRecorder(mediaStream);
    } catch (_) {
      finishGroqStop(false);
      startWebSpeechFallback();
      return;
    }

    mediaRecorder = rec;

    rec.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    };

    rec.onerror = () => {
      clearChunkTimer();
      finishGroqStop(false);
      startWebSpeechFallback();
    };

    rec.onstop = async () => {
      const stillActiveGroq =
        isListening && activeMode === "groq" && !groqStopping && activeSessionId === sessionId;
      const wasFinalSlice = !stillActiveGroq;

      const mime = rec.mimeType || groqChunkMime || "audio/webm";
      const blob = new Blob(chunks, { type: mime });

      if (stillActiveGroq && mediaStream) {
        // Restart a fresh MediaRecorder immediately so the next ~2.5s chunk is standalone.
        startGroqRecorderSlice(sessionId);
      }

      if (blob.size >= MIN_AUDIO_BYTES) {
        try {
          const b64 = await blobToBase64(blob);
          setComponentValue({
            event_id: nextEventId(),
            session_id: sessionId,
            provider: "groq",
            chunk_audio_b64: b64,
            filename: filenameForMime(mime),
            is_final: wasFinalSlice,
          });
        } catch (_) {
          // Ignore single chunk encoding error; next slice continues.
        }
      }

      if (wasFinalSlice && activeMode === "groq") {
        finishGroqStop(true, "", "");
      }
    };

    try {
      rec.start();
    } catch (_) {
      finishGroqStop(false);
      startWebSpeechFallback();
      return;
    }

    clearChunkTimer();
    chunkTimer = window.setTimeout(() => {
      if (mediaRecorder === rec && rec.state === "recording") {
        try {
          rec.stop();
        } catch (_) {}
      }
    }, CHUNK_MS);
  }

  async function startGroqSession() {
    if (
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia ||
      !window.MediaRecorder
    ) {
      startWebSpeechFallback();
      return;
    }

    const sessionId = nextSessionId();
    activeSessionId = sessionId;
    activeMode = "groq";
    isListening = true;
    groqStopping = false;
    setActiveTabUI("voice", true);
    setStatus("Listening...", "listening");

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (_) {
      activeMode = "none";
      isListening = false;
      startWebSpeechFallback("Microphone permission denied.");
      return;
    }

    // Check if user already clicked stop while awaiting mic permission
    if (!isListening || activeMode !== "groq" || activeSessionId !== sessionId) {
      releaseMediaStream();
      return;
    }

    groqChunkMime = pickMimeType();
    startGroqRecorderSlice(sessionId);
  }

  function startWebSpeechFallback(priorError) {
    if (!SpeechRecognition) {
      activeMode = "none";
      isListening = false;
      setActiveTabUI("text", false);
      setStatus(
        priorError || "Live voice input requires Chrome or Edge.",
        "error"
      );
      window.setTimeout(focusParentTextareaAtEnd, 0);
      return;
    }

    const sessionId = nextSessionId();
    activeSessionId = sessionId;
    activeMode = "web_speech";
    manualStop = false;
    webSpeechError = "";

    const rec = new SpeechRecognition();
    rec.lang = "en-US";
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    rec.onstart = () => {
      isListening = true;
      setActiveTabUI("voice", true);
      setStatus("Listening...", "listening");
    };

    rec.onresult = (event) => {
      let finalPart = "";
      let interimPart = "";
      for (let i = 0; i < event.results.length; i += 1) {
        const chunk = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalPart += chunk;
        } else {
          interimPart += chunk;
        }
      }
      const spoken = (finalPart + interimPart).trimStart();
      if (!spoken) return;

      setComponentValue({
        event_id: nextEventId(),
        session_id: sessionId,
        provider: "web_speech",
        text: spoken,
        is_final: interimPart.length === 0 && finalPart.length > 0,
      });
    };

    rec.onerror = (event) => {
      if (event.error === "aborted" && manualStop) return;
      if (event.error === "no-speech") {
        webSpeechError = "No speech detected.";
      } else if (
        event.error === "not-allowed" ||
        event.error === "service-not-allowed"
      ) {
        webSpeechError = "Microphone permission denied.";
      } else {
        webSpeechError = `Voice error: ${event.error}`;
      }
    };

    rec.onend = () => {
      recognition = null;
      activeMode = "none";
      isListening = false;
      setActiveTabUI("text", false);
      if (webSpeechError) {
        setStatus(webSpeechError, "error");
        webSpeechError = "";
      } else {
        setStatus("", "");
      }
      window.setTimeout(focusParentTextareaAtEnd, 0);
    };

    recognition = rec;
    try {
      rec.start();
    } catch (_) {
      recognition = null;
      activeMode = "none";
      isListening = false;
      setActiveTabUI("text", false);
      setStatus("Unable to start voice input.", "error");
      window.setTimeout(focusParentTextareaAtEnd, 0);
    }
  }

  function stopActiveVoice(options) {
    const opts = options || {};
    const switchToText = opts.switchToText !== false;
    const abortWebSpeech = Boolean(opts.abortWebSpeech);

    if (activeMode === "groq") {
      clearChunkTimer();
      groqStopping = true;
      const rec = mediaRecorder;
      if (rec && rec.state === "recording") {
        try {
          rec.stop();
          return;
        } catch (_) {}
      }
      finishGroqStop(switchToText, "", "");
      return;
    }

    if (activeMode === "web_speech" && recognition) {
      manualStop = true;
      try {
        if (abortWebSpeech) {
          recognition.abort();
        } else {
          recognition.stop();
        }
      } catch (_) {}
      return;
    }

    if (switchToText) {
      setActiveTabUI("text", false);
      setStatus("", "");
      window.setTimeout(focusParentTextareaAtEnd, 0);
    }
  }

  function startVoice() {
    if (groqAvailable && !forceWebSpeech) {
      startGroqSession();
    } else {
      startWebSpeechFallback();
    }
  }

  if (textBtn) {
    textBtn.addEventListener("click", () => {
      webSpeechError = "";
      if (isListening || recognition || mediaRecorder) {
        stopActiveVoice({ switchToText: true, abortWebSpeech: false });
      } else {
        setActiveTabUI("text", false);
        setStatus("", "");
        focusParentTextareaAtEnd();
      }
    });
  }

  if (voiceBtn) {
    voiceBtn.addEventListener("click", () => {
      if (isListening || recognition || mediaRecorder) {
        stopActiveVoice({ switchToText: true, abortWebSpeech: false });
      } else {
        startVoice();
      }
    });
  }

  function onRender(event) {
    if (!event.data || event.data.type !== "streamlit:render") return;
    const args = event.data.args || {};
    const prevForce = forceWebSpeech;
    groqAvailable = Boolean(args.groq_available);
    forceWebSpeech = Boolean(args.force_web_speech);
    existingText = typeof args.existing_text === "string" ? args.existing_text : "";

    // If Groq failed mid-session on Python side, switch seamlessly to Web Speech.
    if (forceWebSpeech && !prevForce && activeMode === "groq" && isListening) {
      finishGroqStop(false);
      startWebSpeechFallback();
    }

    attachParentAnalyzeGuard();
    setFrameHeight();

    // Auto-focus parent textarea once on initial mount so blinking cursor shows immediately.
    if (!initialFocusDone) {
      initialFocusDone = true;
      let attempts = 0;
      const tryFocus = () => {
        try {
          const doc = window.parent.document;
          const active = doc.activeElement;
          if (active && active !== doc.body && active !== window.frameElement) {
            return;
          }
        } catch (_) {
          return;
        }
        if (focusParentTextareaAtEnd() || attempts >= 8) return;
        attempts += 1;
        window.setTimeout(tryFocus, 60);
      };
      tryFocus();
    }
  }

  window.addEventListener("message", onRender);
  window.addEventListener("resize", setFrameHeight);
  window.addEventListener("beforeunload", () => {
    detachParentAnalyzeGuard();
    clearChunkTimer();
    releaseMediaStream();
    if (recognition) {
      manualStop = true;
      try {
        recognition.abort();
      } catch (_) {}
      recognition = null;
    }
  });

  postToStreamlit("streamlit:componentReady", { apiVersion: 1 });
  setFrameHeight();
})();
