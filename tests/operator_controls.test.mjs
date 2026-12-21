import test from "node:test";
import assert from "node:assert/strict";

import { downsampleToInt16 } from "../static/audio_pcm.js";
import { createOperatorController } from "../static/operator_controls.js";

function makeFakeElement(tagName = "div") {
  const listeners = new Map();
  const el = {
    tagName,
    value: "",
    disabled: false,
    textContent: "",
    children: [],
    ownerDocument: {
      createElement: (tag) => makeFakeElement(tag),
    },
    set innerHTML(val) {
      if (val === "") this.children = [];
    },
    appendChild(child) {
      this.children.push(child);
      if (!this.value && child.value) {
        this.value = child.value;
      }
    },
    addEventListener(type, fn) {
      listeners.set(type, fn);
    },
    async dispatch(type) {
      const fn = listeners.get(type);
      if (fn) await fn({ target: el });
    },
  };
  return el;
}

test("downsampleToInt16 clamps 16kHz and averages 48kHz to 16kHz", () => {
  const sameRate = downsampleToInt16(new Float32Array([1.5, -1.5, 0]), 16000, 16000);
  assert.deepEqual(Array.from(sameRate), [32767, -32768, 0]);

  const down = downsampleToInt16(new Float32Array([0.3, 0.3, 0.3, 0.0, 0.0, 0.0]), 48000, 16000);
  assert.equal(down.length, 2);
  assert.ok(down[0] > 9000);
  assert.equal(down[1], 0);
});

test("createOperatorController syncs snapshot, locks during remote switch, and rolls back on error", async () => {
  const selectEl = makeFakeElement("select");
  const switchBtnEl = makeFakeElement("button");
  const pureTamilBtnEl = makeFakeElement("button");

  const requests = [];
  let failNextSwitch = false;
  const errors = [];

  const fetchImpl = async (url, opts = {}) => {
    requests.push({ url, opts });
    if (url === "/api/models") {
      return {
        ok: true,
        async json() {
          return {
            current_model: "large-v3",
            switching: false,
            pure_tamil_words: false,
            models: [
              { id: "large-v3", label: "large-v3" },
              { id: "medium", label: "medium" },
            ],
          };
        },
      };
    }
    if (url === "/api/model") {
      if (failNextSwitch) {
        return {
          ok: false,
          status: 500,
          async json() {
            return { detail: "Model switch failed" };
          },
        };
      }
      return {
        ok: true,
        async json() {
          return { status: "ok", model: "medium" };
        },
      };
    }
    if (url === "/api/pure-tamil") {
      return {
        ok: true,
        async json() {
          return { status: "ok", pure_tamil_words: true };
        },
      };
    }
    throw new Error(`Unexpected URL ${url}`);
  };

  const controller = createOperatorController({
    selectEl,
    switchBtnEl,
    pureTamilBtnEl,
    fetchImpl,
    onSwitchError: (msg) => errors.push(msg),
  });

  await controller.refresh();
  assert.equal(selectEl.children.length, 2);
  assert.equal(selectEl.value, "large-v3");
  assert.equal(pureTamilBtnEl.textContent, "Pure-Tamil words: Off");

  // Remote switch locks both selectEl and switchBtnEl
  controller.applySnapshot({ current_model: "large-v3", switching: true });
  assert.equal(selectEl.disabled, true);
  assert.equal(switchBtnEl.disabled, true);
  assert.equal(switchBtnEl.textContent, "Switching...");

  controller.applySnapshot({ current_model: "large-v3", switching: false });
  assert.equal(selectEl.disabled, false);
  assert.equal(switchBtnEl.textContent, "Switch Model");

  // Failed switch reverts dropdown value
  failNextSwitch = true;
  selectEl.value = "medium";
  await controller.switchModel("medium");
  assert.equal(selectEl.value, "large-v3");
  assert.deepEqual(errors, ["Model switch failed"]);

  // Pure-Tamil words toggle updates button label
  await controller.togglePureTamil();
  assert.equal(pureTamilBtnEl.textContent, "Pure-Tamil words: On");
  assert.equal(requests.at(-1).url, "/api/pure-tamil");
});
