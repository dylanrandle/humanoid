/* Keep Vuer input tied to fresh, visible WebXR frames and a server clock bound. */
(() => {
  const url = new URL(location.href);
  url.searchParams.set("frameloop", "always");
  url.searchParams.set(
    "ws",
    `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`,
  );
  history.replaceState(null, "", url);
  // Vuer's pinned client resolves controller profiles/models from this CDN by
  // default. Keep its standard loader, but serve those exact assets locally.
  const nativeFetch = window.fetch.bind(window);
  const profileCdn =
    "https://cdn.jsdelivr.net/npm/@webxr-input-profiles/assets@1.0/dist/profiles/";
  window.fetch = (input, options) => {
    const address = input instanceof Request ? input.url : String(input);
    if (!address.startsWith(profileCdn)) return nativeFetch(input, options);
    const local = new URL(
      `/quest-assets/xr-profiles/${address.slice(profileCdn.length)}`,
      location.origin,
    );
    return nativeFetch(
      input instanceof Request ? new Request(local, input) : local,
      options,
    );
  };
  const sockets = new Set();
  const NativeSocket = window.WebSocket;
  let xrSession = null;
  let lastFrame = -Infinity;
  let lastSend = 0;
  let arranging = false;
  let preferences = {
    follow_head: false,
    scale: 1,
    show_ghost: false,
    relative_pose: null,
  };
  const preferenceKey = "humanoid.quest.panel.v1";
  try {
    const saved = JSON.parse(
      window.localStorage?.getItem(preferenceKey) || "null",
    );
    if (
      saved &&
      typeof saved.follow_head === "boolean" &&
      typeof saved.show_ghost === "boolean" &&
      Number.isFinite(saved.scale) &&
      saved.scale >= 0.3 &&
      saved.scale <= 4 &&
      (saved.relative_pose === null ||
        (Array.isArray(saved.relative_pose) &&
          saved.relative_pose.length === 16 &&
          saved.relative_pose.every(Number.isFinite)))
    ) {
      preferences = {
        follow_head: saved.follow_head,
        scale: saved.scale,
        show_ghost: saved.show_ghost,
        relative_pose: saved.relative_pose,
      };
    }
  } catch {
    /* Storage may be disabled; the session still works. */
  }
  const sendLayout = (recenter = false) => {
    for (const socket of sockets) {
      if (socket.readyState === NativeSocket.OPEN)
        socket.send(
          JSON.stringify({ kind: "layout", arranging, preferences, recenter }),
        );
    }
    updateControls();
  };
  const updateControls = () => {
    const labels = {
      "quest-arrange": arranging ? "Finish arranging" : "Arrange camera",
      "quest-follow": preferences.follow_head ? "Place in room" : "Follow head",
      "quest-ghost": preferences.show_ghost
        ? "Hide command ghost"
        : "Show command ghost",
    };
    for (const [id, label] of Object.entries(labels)) {
      const button = document.querySelector(`#${id}`);
      if (button) button.textContent = label;
    }
  };
  const closeInputs = () => {
    for (const socket of sockets)
      socket.close(1000, "WebXR paused; release grips to reconnect");
  };
  const supportedController = (source) =>
    source.profiles.includes("meta-quest-touch-plus");
  const restrictControllers = (session) => {
    // Quest can expose emulated hand controllers even without hand-tracking.
    // Keep unsupported profiles out of Vuer's model loader and control state.
    const sources = Object.getOwnPropertyDescriptor(
      XRSession.prototype,
      "inputSources",
    ).get;
    Object.defineProperty(session, "inputSources", {
      get: () => Array.from(sources.call(session)).filter(supportedController),
    });
    session.addEventListener("inputsourceschange", (event) => {
      for (const key of ["added", "removed"])
        Object.defineProperty(event, key, {
          value: Array.from(event[key]).filter(supportedController),
        });
    });
  };
  window.WebSocket = class extends NativeSocket {
    constructor(address, protocols) {
      super(address, protocols);
      if (new URL(address, location.href).pathname !== "/ws") return;
      sockets.add(this);
      this.addEventListener("close", () => sockets.delete(this));
      this.addEventListener("message", (event) => {
        if (typeof event.data !== "string") return;
        event.stopImmediatePropagation();
        const message = JSON.parse(event.data);
        if (message.kind === "clock") {
          super.send(
            JSON.stringify({
              kind: "clock",
              nonce: message.nonce,
              client_ms: Date.now(),
            }),
          );
          sendLayout();
        }
        if (message.kind === "preferences") {
          preferences = message.preferences;
          arranging = message.arranging;
          try {
            window.localStorage?.setItem(
              preferenceKey,
              JSON.stringify(preferences),
            );
          } catch {
            /* Session-only settings are sufficient. */
          }
          updateControls();
        }
        if (message.kind === "status") {
          const status = document.querySelector("#quest-status");
          if (status)
            status.textContent = message.arranging
              ? "Arranging camera · robot input paused"
              : message.tracking
                ? message.engaged
                  ? "Quest connected · grip held"
                  : "Tracking ready · hold a grip to control"
                : "Release grips and face buttons to arm · check controller tracking";
        }
      });
    }
    send(data) {
      if (
        xrSession &&
        (xrSession.visibilityState !== "visible" ||
          performance.now() - lastFrame > 150)
      ) {
        this.close(1000, "Tracking paused");
        return;
      }
      super.send(data);
    }
  };
  if (navigator.xr) {
    for (const method of ["requestSession", "offerSession"]) {
      if (typeof navigator.xr[method] !== "function") continue;
      const request = navigator.xr[method].bind(navigator.xr);
      navigator.xr[method] = async (mode, options = {}) => {
        // Physical controllers are required; optional hand models use another CDN.
        // Keep the operator's real surroundings visible. No automatic opaque-VR fallback.
        const session = await request(
          mode === "immersive-vr" ? "immersive-ar" : mode,
          {
            ...options,
            optionalFeatures: [
              ...new Set([
                ...(options.optionalFeatures || []).filter(
                  (feature) => feature !== "hand-tracking",
                ),
                "layers",
                "local-floor",
              ]),
            ],
          },
        );
        restrictControllers(session);
        xrSession = session;
        lastFrame = performance.now();
        session.addEventListener("visibilitychange", () => {
          if (session.visibilityState !== "visible") closeInputs();
        });
        session.addEventListener("end", () => {
          xrSession = null;
          closeInputs();
        });
        // Vuer's stock XR store uses local-floor; fixed planes must share that origin.
        const referenceSpace =
          await session.requestReferenceSpace("local-floor");
        referenceSpace.addEventListener?.("reset", () => {
          arranging = true;
          sendLayout(true);
        });
        const pressed = new Set();
        const tick = (_time, frame) => {
          lastFrame = performance.now();
          const tracked = new Set();
          let pointerPose = null;
          let dragging = false;
          let resize = 0;
          let distance = 0;
          for (const source of session.inputSources) {
            const pose =
              source.gripSpace &&
              frame.getPose(source.gripSpace, referenceSpace);
            if (!pose) continue;
            tracked.add(source.handedness);
            // Indices follow the bundled Touch Plus xr-standard profile.
            const gamepad = source.gamepad;
            const edge = (index) => {
              const key = `${source.handedness}:${index}`;
              const down = !!gamepad?.buttons[index]?.pressed;
              const rising = down && !pressed.has(key);
              if (down) pressed.add(key);
              else pressed.delete(key);
              return rising;
            };
            if (source.handedness === "right") {
              if (edge(3)) {
                arranging = !arranging;
                sendLayout();
              }
              pointerPose = pose.transform?.matrix
                ? Array.from(pose.transform.matrix)
                : null;
              dragging = !!gamepad?.buttons[0]?.pressed;
              resize = gamepad?.axes[2] || 0;
              distance = gamepad?.axes[3] || 0;
            } else {
              if (edge(3) && arranging) sendLayout(true);
              if (edge(4) && arranging) {
                preferences.show_ghost = !preferences.show_ghost;
                sendLayout();
              }
              if (edge(5) && arranging) {
                preferences.follow_head = !preferences.follow_head;
                sendLayout();
              }
            }
          }
          if (
            session.visibilityState === "visible" &&
            tracked.has("left") &&
            tracked.has("right") &&
            lastFrame - lastSend >= 15
          ) {
            const now = Date.now();
            const viewer = frame.getViewerPose?.(referenceSpace);
            for (const socket of sockets) {
              if (socket.readyState === NativeSocket.OPEN) {
                socket.send(
                  JSON.stringify({
                    kind: "frame",
                    client_ms: now,
                    frame_ms: now,
                    viewer_pose: viewer
                      ? Array.from(viewer.transform.matrix)
                      : null,
                    pointer_pose: pointerPose,
                    dragging,
                    resize,
                    distance,
                  }),
                );
              }
            }
            lastSend = lastFrame;
          }
          session.requestAnimationFrame(tick);
        };
        session.requestAnimationFrame(tick);
        return session;
      };
    }
  }
  window.addEventListener("pagehide", closeInputs);
  document.addEventListener("DOMContentLoaded", () => {
    // Vuer mounts its entry controls asynchronously. Keep its native AR handler
    // and React-owned nodes; only hide the redundant VR choice in this pair.
    const hideVrEntry = () => {
      for (const button of document.querySelectorAll("button")) {
        if (button.textContent.trim() !== "Virtual Reality") continue;
        const siblings = button.parentElement?.querySelectorAll("button") || [];
        if (
          Array.from(siblings).some(
            (sibling) => sibling.textContent.trim() === "Pass-through",
          )
        ) {
          button.hidden = true;
          button.style.display = "none";
        }
      }
    };
    hideVrEntry();
    new MutationObserver(hideVrEntry).observe(document.body, {
      childList: true,
      subtree: true,
      characterData: true,
    });
    const status = document.createElement("div");
    status.id = "quest-status";
    status.textContent =
      "Enter passthrough · release grips to arm · R stick click arranges camera";
    Object.assign(status.style, {
      position: "fixed",
      bottom: "14px",
      left: "14px",
      zIndex: "9999",
      color: "white",
      background: "#152531",
      padding: "10px",
      borderRadius: "8px",
      pointerEvents: "none",
    });
    document.body.append(status);
    const controls = document.createElement("div");
    Object.assign(controls.style, {
      position: "fixed",
      top: "14px",
      left: "14px",
      zIndex: "9999",
      display: "flex",
      gap: "8px",
      flexWrap: "wrap",
    });
    const actions = {
      "quest-arrange": () => {
        arranging = !arranging;
        sendLayout();
      },
      "quest-recenter": () => {
        arranging = true;
        sendLayout(true);
      },
      "quest-follow": () => {
        arranging = true;
        preferences.follow_head = !preferences.follow_head;
        sendLayout();
      },
      "quest-ghost": () => {
        preferences.show_ghost = !preferences.show_ghost;
        sendLayout();
      },
    };
    for (const [id, action] of Object.entries(actions)) {
      const button = document.createElement("button");
      button.id = id;
      button.textContent = "Recenter";
      button.addEventListener("click", action);
      controls.append(button);
    }
    const dashboardUrl = document.querySelector(
      'meta[name="quest-dashboard"]',
    )?.content;
    if (dashboardUrl) {
      const dashboard = document.createElement("a");
      dashboard.href = dashboardUrl;
      dashboard.target = "_blank";
      dashboard.rel = "noopener noreferrer";
      dashboard.textContent = "Open dashboard window";
      dashboard.addEventListener("click", () => {
        arranging = true;
        sendLayout();
      });
      controls.append(dashboard);
    }
    document.body.append(controls);
    updateControls();
  });
})();
