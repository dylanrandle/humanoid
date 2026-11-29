import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";

const source = await readFile(
  new URL("../../../src/humanoid/ui/quest/guard.js", import.meta.url),
  "utf8",
);

async function browser(method = "requestSession") {
  const requests = [];
  let now = 100;
  let draw;
  let domReady;
  let mutated;
  const events = new Map();
  class Session {
    visibilityState = "visible";
    sources = ["left", "right"].map((handedness) => ({
      handedness,
      profiles: ["meta-quest-touch-plus", "generic-trigger"],
      gripSpace: {},
      gamepad: { buttons: Array.from({length: 6}, () => ({pressed: false})), axes: [0, 0, 0, 0] },
    }));
    get inputSources() {
      return this.sources;
    }
    async requestReferenceSpace() {
      return {};
    }
    requestAnimationFrame(fn) {
      draw = fn;
    }
    addEventListener(name, fn) {
      events.set(name, fn);
    }
  }
  const session = new Session();
  class Socket {
    static OPEN = 1;
    readyState = 1;
    messages = [];
    events = new Map();
    addEventListener(name, fn) {
      this.events.set(name, fn);
    }
    send(message) {
      this.messages.push(message);
    }
    close() {
      this.readyState = 3;
      this.events.get("close")?.();
    }
  }
  const fetched = [];
  const window = {
    WebSocket: Socket,
    addEventListener() {},
    fetch(input) {
      fetched.push(input instanceof Request ? input.url : String(input));
    },
  };
  const context = {
    window,
    location: new URL("https://triskel.local:8443"),
    history: { replaceState() {} },
    URL,
    Request,
    XRSession: Session,
    performance: { now: () => now },
    navigator: {
      xr: Object.fromEntries(
        ["requestSession", "offerSession"].map((name) => [
          name,
          async (mode, options) => {
            requests.push({ name, mode, options });
            return session;
          },
        ]),
      ),
    },
    document: {
      addEventListener(name, callback) {
        if (name === "DOMContentLoaded") domReady = callback;
      },
      querySelector() {},
    },
    MutationObserver: class {
      constructor(callback) { mutated = callback; }
      observe() {}
    },
  };
  vm.runInNewContext(source, context);
  const socket = new window.WebSocket("wss://triskel.local:8443/ws");
  await context.navigator.xr[method]("immersive-vr", {
    optionalFeatures: ["hand-tracking", "local-floor", "layers"],
  });
  return {
    socket,
    session,
    events,
    window,
    fetched,
    requests,
    document: context.document,
    mount() { domReady(); },
    mutate() { mutated(); },
    draw(tracked = true) {
      now += 20;
      draw(now, { getPose: () => (tracked ? {} : null) });
    },
    advance(ms) {
      now += ms;
    },
  };
}

test("Quest hides only the VR entry after Vuer mounts or remounts its controls", async () => {
  const page = await browser();
  const element = (textContent = "") => ({
    textContent, style: {}, hidden: false, append() {}, addEventListener() {},
  });
  let buttons = [];
  page.document.body = element();
  page.document.createElement = () => element();
  page.document.querySelectorAll = () => buttons;
  page.mount(); // Vuer's React controls have not mounted yet.
  for (let mount = 0; mount < 2; mount++) {
    const vr = element("Virtual Reality");
    const ar = element("Pass-through");
    const unrelated = element("Virtual Reality");
    let entered = false;
    ar.onclick = () => { entered = true; };
    const parent = { querySelectorAll: () => [vr, ar] };
    vr.parentElement = ar.parentElement = parent;
    buttons = [vr, ar, unrelated];
    page.mutate();
    assert.equal(vr.hidden, true);
    assert.equal(vr.style.display, "none");
    assert.equal(ar.hidden, false);
    assert.equal(ar.style.display, undefined);
    ar.onclick();
    assert.equal(entered, true);
    assert.equal(unrelated.hidden, false);
  }
});

test("Quest pulses require native frames and both tracked controllers", async () => {
  const page = await browser();
  page.draw();
  assert.equal(JSON.parse(page.socket.messages.at(-1)).kind, "frame");
  const count = page.socket.messages.length;
  page.draw(false);
  page.session.sources.pop();
  page.draw();
  assert.equal(page.socket.messages.length, count);
  page.advance(200);
  page.socket.send(new Uint8Array([1]));
  assert.equal(page.socket.readyState, 3);
  assert.equal(page.socket.messages.length, count);
});

test("Quest visibility loss and session end close input transport", async () => {
  for (const event of ["visibilitychange", "end"]) {
    const page = await browser();
    page.session.visibilityState = "hidden";
    page.events.get(event)();
    assert.equal(page.socket.readyState, 3);
  }
});

test("Quest clock handshake stays out of Vuer's binary message handler", async () => {
  const page = await browser();
  let intercepted = false;
  page.socket.events.get("message")({
    data: JSON.stringify({ kind: "clock", nonce: "challenge" }),
    stopImmediatePropagation() {
      intercepted = true;
    },
  });
  const reply = page.socket.messages.map(JSON.parse).find(message => message.kind === "clock");
  assert.equal(intercepted, true);
  assert.equal(reply.nonce, "challenge");
  assert.ok(reply.client_ms > 0);
});

test("Quest profiles and model requests stay local, including Request objects", async () => {
  const page = await browser();
  const cdn =
    "https://cdn.jsdelivr.net/npm/@webxr-input-profiles/assets@1.0/dist/profiles/";
  await page.window.fetch(cdn + "profilesList.json");
  await page.window.fetch(new Request(cdn + "meta-quest-touch-plus/left.glb"));
  assert.deepEqual(page.fetched, [
    "https://triskel.local:8443/quest-assets/xr-profiles/profilesList.json",
    "https://triskel.local:8443/quest-assets/xr-profiles/meta-quest-touch-plus/left.glb",
  ]);
});

for (const method of ["requestSession", "offerSession"]) {
  test(`Quest ${method} disables hand tracking and installs the frame guard`, async () => {
    const page = await browser(method);
    assert.equal(page.requests[0].name, method);
    assert.equal(page.requests[0].mode, "immersive-ar");
    assert.deepEqual(Array.from(page.requests[0].options.optionalFeatures), [
      "local-floor",
      "layers",
    ]);
    page.draw();
    assert.equal(JSON.parse(page.socket.messages.at(-1)).kind, "frame");
    page.session.visibilityState = "hidden";
    page.events.get("visibilitychange")();
    assert.equal(page.socket.readyState, 3);
  });
}

test("Quest emulated hands are excluded from initial sources and source-change events", async () => {
  const page = await browser("offerSession");
  const controller = page.session.sources[0];
  const hand = {
    handedness: "right",
    profiles: ["meta-fixed-hand", "generic-hand-select"],
    gripSpace: {},
  };
  page.session.sources = [controller, hand];
  assert.deepEqual(Array.from(page.session.inputSources), [controller]);
  const event = { added: [hand, controller], removed: [hand] };
  page.events.get("inputsourceschange")(event);
  assert.deepEqual(Array.from(event.added), [controller]);
  assert.deepEqual(Array.from(event.removed), []);
  page.draw();
  assert.equal(page.socket.messages.length, 0);
});

test("Arrange gestures send the interlock before a frame and require a new click to finish", async () => {
  const page = await browser();
  const right = page.session.sources[1];
  right.gamepad.buttons[3].pressed = true;
  page.draw();
  let messages = page.socket.messages.map(JSON.parse);
  assert.equal(messages[0].kind, "layout");
  assert.equal(messages[0].arranging, true);
  assert.equal(messages[1].kind, "frame");
  page.draw();
  assert.equal(page.socket.messages.map(JSON.parse).filter(m => m.kind === "layout").length, 1);
  right.gamepad.buttons[3].pressed = false;
  page.draw();
  right.gamepad.buttons[3].pressed = true;
  page.draw();
  messages = page.socket.messages.map(JSON.parse).filter(m => m.kind === "layout");
  assert.equal(messages.at(-1).arranging, false);
});

test("Y toggles head-follow on and off on separate presses while arranging", async () => {
  const page = await browser();
  page.session.sources[1].gamepad.buttons[3].pressed = true;
  page.draw();
  const left = page.session.sources[0];
  left.gamepad.buttons[5].pressed = true;
  page.draw();
  page.draw(); // Holding Y must not toggle repeatedly.
  left.gamepad.buttons[5].pressed = false;
  page.draw();
  left.gamepad.buttons[5].pressed = true;
  page.draw();
  const layouts = page.socket.messages.map(JSON.parse).filter(m => m.kind === "layout");
  assert.deepEqual(layouts.map(m => m.preferences.follow_head), [false, true, false]);
  assert.ok(layouts.every(m => m.arranging));
});
