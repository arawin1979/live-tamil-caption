/**
 * Shared zero-build Operator controls module for index.html and stats.html.
 */
export function createOperatorController({
  selectEl,
  switchBtnEl = null,
  pureTamilBtnEl = null,
  fetchImpl = (...args) => globalThis.fetch(...args),
  onSwitchStart = null,
  onSwitchEnd = null,
  onSwitchError = null,
}) {
  let activeModel = "";
  let switching = false;
  let pureTamilEnabled = false;
  let catalogSignature = "";
  let localRequestInFlight = false;

  // Sync disabled states and button labels with current switching/Pure-Tamil flags.
  function renderControls() {
    if (selectEl) {
      selectEl.disabled = switching;
    }
    // Bind explicit button mode (stats.html) or instant-on-change mode (index.html).
  if (switchBtnEl) {
      switchBtnEl.disabled = switching;
      switchBtnEl.textContent = switching ? "Switching..." : "Switch Model";
    }
    if (pureTamilBtnEl) {
      pureTamilBtnEl.textContent = `Pure-Tamil words: ${pureTamilEnabled ? "On" : "Off"}`;
    }
  }

  function applySnapshot(snap) {
    if (!snap || typeof snap !== "object") return;

    // Rebuild <option> nodes only when the catalog changes so open dropdown focus isn't lost.
    const list = snap.models || snap.available_models || [];
    const sig = list.map((m) => (typeof m === "string" ? m : m.id)).join(",");
    if (selectEl && sig && sig !== catalogSignature) {
      catalogSignature = sig;
      const prevVal = selectEl.value;
      selectEl.innerHTML = "";
      for (const m of list) {
        const id = typeof m === "string" ? m : m.id;
        const label = typeof m === "string" ? m : (m.label || m.id);
        const opt = selectEl.ownerDocument.createElement("option");
        opt.value = id;
        opt.textContent = label;
        selectEl.appendChild(opt);
      }
      if (prevVal && list.some((m) => (typeof m === "string" ? m : m.id) === prevVal)) {
        selectEl.value = prevVal;
      }
    }

    const serverModel = snap.current_model || snap.current || snap.name || "";
    const serverChanged = Boolean(serverModel && serverModel !== activeModel);
    if (serverModel) {
      activeModel = serverModel;
    }

    // Lock controls during both locally initiated requests and cross-page switches.
    switching = Boolean(snap.switching) || localRequestInFlight;

    // In instant-switch mode (no Switch button) or after a remote change, keep dropdown aligned with server.
    if (selectEl && serverModel && (serverChanged || !switchBtnEl || !selectEl.value)) {
      selectEl.value = serverModel;
    }

    if (typeof snap.pure_tamil_words === "boolean") {
      pureTamilEnabled = snap.pure_tamil_words;
    }

    renderControls();
  }

  // Fetch canonical Operator state from the server (used on load and when opening idle settings).
  async function refresh() {
    const res = await fetchImpl("/api/models", { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = await res.json();
    applySnapshot(data);
    return data;
  }

  async function switchModel(targetModel = selectEl ? selectEl.value : "") {
    if (!targetModel) return;
    // Skip no-op changes in instant-switch mode while still allowing explicit Switch button retries.
    if (!switchBtnEl && targetModel === activeModel) return;

    localRequestInFlight = true;
    switching = true;
    renderControls();
    if (onSwitchStart) {
      onSwitchStart(targetModel);
    }

    try {
      const res = await fetchImpl("/api/model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: targetModel }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json().catch(() => ({}));
      const nextModel = data.model || data.current_model || targetModel;
      activeModel = nextModel;
      if (data.operator) {
        applySnapshot(data.operator);
      } else if (selectEl) {
        selectEl.value = nextModel;
      }
      if (onSwitchEnd) {
        await onSwitchEnd(nextModel);
      }
    } catch (err) {
      // Revert dropdown to the active server Model if the hot-swap fails.
      if (selectEl && activeModel) {
        selectEl.value = activeModel;
      }
      if (onSwitchError) {
        onSwitchError(err.message || "Switch failed", activeModel);
      }
    } finally {
      localRequestInFlight = false;
      switching = false;
      renderControls();
    }
  }

  // Toggle optional Pure-Tamil loanword replacement and persist via /api/pure-tamil.
  async function togglePureTamil() {
    if (pureTamilBtnEl) {
      pureTamilBtnEl.disabled = true;
    }
    try {
      const res = await fetchImpl("/api/pure-tamil", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !pureTamilEnabled }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.operator) {
          applySnapshot(data.operator);
        } else if (typeof data.pure_tamil_words === "boolean") {
          pureTamilEnabled = data.pure_tamil_words;
          renderControls();
        }
      }
    } catch (_err) {
    } finally {
      if (pureTamilBtnEl) {
        pureTamilBtnEl.disabled = false;
      }
    }
  }

  // Bind explicit button mode (stats.html) or instant-on-change mode (index.html).
  if (switchBtnEl) {
    switchBtnEl.addEventListener("click", () => {
      switchModel();
    });
  } else if (selectEl) {
    selectEl.addEventListener("change", () => {
      switchModel();
    });
  }

  if (pureTamilBtnEl) {
    pureTamilBtnEl.addEventListener("click", () => {
      togglePureTamil();
    });
  }

  return {
    applySnapshot,
    refresh,
    switchModel,
    togglePureTamil,
    isSwitching: () => switching,
    getActiveModel: () => activeModel,
  };
}
