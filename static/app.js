(() => {
  const MAX_POINTS = 90;
  let historyData = [];
  let ws = null;
  let reconnectTimer = null;
  let wsPingTimer = null;
  let latestJetsonInfo = null;

  // Real-time Anomaly & Alert State
  let alertConfig = {
    alerts_enabled: true,
    mode: "hybrid",
    baseline_window: 60,
    cooldown_sec: 20,
    temp_min: 18.0,
    temp_max: 34.0,
    temp_delta: 3.0,
    humi_min: 20.0,
    humi_max: 70.0,
    humi_delta: 12.0,
    power_min: 0.0,
    power_max: 250.0,
    power_delta_high: 100.0,
    power_delta_low: 40.0,
  };
  let baselineInfo = null;
  let activeAnomalies = [];
  let alertHistory = [];
  const seenAlertIds = new Set();

  let soundEnabled = localStorage.getItem("sensor_alert_sound") !== "off";
  let audioCtx = null;

  // DOM Elements
  const wsDot = document.getElementById("ws-status-dot");
  const wsText = document.getElementById("ws-status-text");
  const deviceIdTag = document.getElementById("device-id-tag");
  const lastUpdatedTag = document.getElementById("last-updated-tag");
  const totalSamplesBadge = document.getElementById("total-samples-badge");

  // Jetson System & Remote URL Elements
  const jetsonModelEl = document.getElementById("jetson-model");
  const jetsonSocTempEl = document.getElementById("jetson-soc-temp");
  const jetsonRamEl = document.getElementById("jetson-ram");
  const jetsonLanUrlEl = document.getElementById("jetson-lan-url");
  const jetsonPublicUrlEl = document.getElementById("jetson-public-url");

  // Remote Modal Elements
  const remoteModal = document.getElementById("remote-modal");
  const btnRemoteModal = document.getElementById("btn-remote-modal");
  const btnCloseModal = document.getElementById("btn-close-modal");
  const remoteQrImg = document.getElementById("remote-qr-img");
  const modalPrimaryUrl = document.getElementById("modal-primary-url");
  const modalProviderBadge = document.getElementById("modal-provider-badge");
  const modalSetupTip = document.getElementById("modal-setup-tip");
  const btnCopyUrl = document.getElementById("btn-copy-url");
  const btnShareUrl = document.getElementById("btn-share-url");

  // Alert Banner, Cards, Log, Toast & Config Modal Elements
  const liveAlertBanner = document.getElementById("live-alert-banner");
  const alertBannerTitle = document.getElementById("alert-banner-title");
  const alertBannerSub = document.getElementById("alert-banner-sub");
  const btnToggleSound = document.getElementById("btn-toggle-sound");
  const btnBrowserNotify = document.getElementById("btn-browser-notify");
  const selectAlertTest = document.getElementById("select-alert-test");
  const btnRunAlertTest = document.getElementById("btn-run-alert-test");

  const cardTemp = document.getElementById("card-temperature");
  const cardHumi = document.getElementById("card-humidity");
  const cardPower = document.getElementById("card-power");
  const badgeAlertTemp = document.getElementById("badge-alert-temperature");
  const badgeAlertHumi = document.getElementById("badge-alert-humidity");
  const badgeAlertPower = document.getElementById("badge-alert-power");
  const baseTempEl = document.getElementById("base-temperature");
  const baseHumiEl = document.getElementById("base-humidity");
  const basePowerEl = document.getElementById("base-power");

  const alertLogList = document.getElementById("alert-log-list");
  const alertCountBadge = document.getElementById("alert-count-badge");
  const btnClearAlerts = document.getElementById("btn-clear-alerts");
  const toastContainer = document.getElementById("alert-toast-container");

  const alertConfigModal = document.getElementById("alert-config-modal");
  const btnAlertModal = document.getElementById("btn-alert-modal");
  const btnOpenAlertCfgInline = document.getElementById("btn-open-alert-cfg-inline");
  const btnCloseAlertModal = document.getElementById("btn-close-alert-modal");
  const btnCancelAlertCfg = document.getElementById("btn-cancel-alert-cfg");
  const btnCalibrateBaseline = document.getElementById("btn-calibrate-baseline");
  const modalBaselineValues = document.getElementById("modal-baseline-values");
  const formAlertConfig = document.getElementById("form-alert-config");
  const cfgSaveStatus = document.getElementById("cfg-save-status");

  // Config Form Inputs
  const cfgAlertsEnabled = document.getElementById("cfg-alerts-enabled");
  const cfgMode = document.getElementById("cfg-mode");
  const cfgBaselineWindow = document.getElementById("cfg-baseline-window");
  const cfgCooldownSec = document.getElementById("cfg-cooldown-sec");
  const cfgTempMin = document.getElementById("cfg-temp-min");
  const cfgTempMax = document.getElementById("cfg-temp-max");
  const cfgTempDelta = document.getElementById("cfg-temp-delta");
  const cfgHumiMin = document.getElementById("cfg-humi-min");
  const cfgHumiMax = document.getElementById("cfg-humi-max");
  const cfgHumiDelta = document.getElementById("cfg-humi-delta");
  const cfgPowerMin = document.getElementById("cfg-power-min");
  const cfgPowerMax = document.getElementById("cfg-power-max");
  const cfgPowerDeltaHigh = document.getElementById("cfg-power-delta-high");
  const cfgPowerDeltaLow = document.getElementById("cfg-power-delta-low");

  // Sensor Metric Elements
  const valTemp = document.getElementById("val-temperature");
  const valHumi = document.getElementById("val-humidity");
  const valMotionPill = document.getElementById("val-motion-pill");
  const valCurrent = document.getElementById("val-current");
  const valPower = document.getElementById("val-power");

  const statTempMinMax = document.getElementById("stat-temp-minmax");
  const statTempAvg = document.getElementById("stat-temp-avg");
  const statHumiMinMax = document.getElementById("stat-humi-minmax");
  const statHumiAvg = document.getElementById("stat-humi-avg");
  const statMotionCount = document.getElementById("stat-motion-count");
  const statMotionRaw = document.getElementById("stat-motion-raw");
  const statCurrentMax = document.getElementById("stat-current-max");
  const statPowerMax = document.getElementById("stat-power-max");
  const statEnergyWh = document.getElementById("stat-energy-wh");

  const serialConsoleList = document.getElementById("serial-console-list");
  const btnSendSample = document.getElementById("btn-send-sample");

  const climateCanvas = document.getElementById("chart-climate");
  const powerCanvas = document.getElementById("chart-power");

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatTime(isoStr) {
    if (!isoStr) return "--:--:--";
    const d = new Date(isoStr);
    if (isNaN(d.getTime())) return "--:--:--";
    return d.toLocaleTimeString("ko-KR", {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  // Unlock Web Audio context on first interaction so real-time chimes can play smoothly
  function ensureAudioContext() {
    if (!audioCtx && (window.AudioContext || window.webkitAudioContext)) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctx();
    }
    if (audioCtx && audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
    return audioCtx;
  }

  document.addEventListener("pointerdown", ensureAudioContext, { once: true });

  function playAlertChime(severity = "warning") {
    if (!soundEnabled) return;
    try {
      const ctx = ensureAudioContext();
      if (!ctx) return;
      const now = ctx.currentTime;
      const notes = severity === "critical" ? [880, 1174.66, 880] : [659.25, 880];
      notes.forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = severity === "critical" ? "triangle" : "sine";
        osc.frequency.setValueAtTime(freq, now + idx * 0.14);
        gain.gain.setValueAtTime(0.0001, now + idx * 0.14);
        gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.14 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.14 + 0.13);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.14);
        osc.stop(now + idx * 0.14 + 0.14);
      });
    } catch (_) {
      // Audio autoplay blocked until user clicks on page
    }
  }

  function updateSoundButtonUI() {
    if (!btnToggleSound) return;
    btnToggleSound.textContent = soundEnabled ? "🔊 경고음 켜짐" : "🔇 경고음 꺼짐";
  }

  function updateBrowserNotifyButtonUI() {
    if (!btnBrowserNotify) return;
    if (!("Notification" in window)) {
      btnBrowserNotify.hidden = true;
      return;
    }
    if (Notification.permission === "granted") {
      btnBrowserNotify.textContent = "📲 브라우저 알림 활성";
    } else if (Notification.permission === "denied") {
      btnBrowserNotify.textContent = "🔕 브라우저 알림 차단됨";
    } else {
      btnBrowserNotify.textContent = "📲 브라우저 알림 켜기";
    }
  }

  if (btnToggleSound) {
    updateSoundButtonUI();
    btnToggleSound.addEventListener("click", () => {
      soundEnabled = !soundEnabled;
      localStorage.setItem("sensor_alert_sound", soundEnabled ? "on" : "off");
      updateSoundButtonUI();
      if (soundEnabled) playAlertChime("warning");
    });
  }

  if (btnBrowserNotify) {
    updateBrowserNotifyButtonUI();
    btnBrowserNotify.addEventListener("click", async () => {
      if (!("Notification" in window)) return;
      if (Notification.permission === "default") {
        try {
          await Notification.requestPermission();
        } catch (_) {}
        updateBrowserNotifyButtonUI();
      } else if (Notification.permission === "granted") {
        showToast({
          title: "브라우저 알림 활성화됨",
          message: "다른 탭을 보고 있을 때도 온습도·전력 이상 발생 시 즉시 알림이 표시됩니다.",
          severity: "warning",
          recorded_at: new Date().toISOString(),
        });
      }
    });
  }

  function showToast(alertItem) {
    if (!toastContainer || !alertItem) return;
    const toast = document.createElement("div");
    const isCrit = alertItem.severity === "critical";
    toast.className = `alert-toast${isCrit ? " toast-critical" : ""}`;
    const icon = alertItem.direction === "low" ? "🔵" : isCrit ? "🚨" : "⚠️";
    toast.innerHTML = `
      <div class="toast-body">
        <div class="toast-title">${icon} ${escapeHtml(alertItem.title)}</div>
        <div class="toast-msg">${escapeHtml(alertItem.message)}</div>
        <div class="toast-meta">${formatTime(alertItem.recorded_at)} · 실시간 이상 감지</div>
      </div>
      <button type="button" class="toast-close" aria-label="알림 닫기">✕</button>
    `;
    const closeBtn = toast.querySelector(".toast-close");
    const removeToast = () => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    };
    if (closeBtn) closeBtn.addEventListener("click", removeToast);

    toastContainer.prepend(toast);
    while (toastContainer.children.length > 4) {
      toastContainer.removeChild(toastContainer.lastElementChild);
    }
    setTimeout(removeToast, 8500);
  }

  function triggerBrowserNotification(alertItem) {
    if (!("Notification" in window) || Notification.permission !== "granted") return;
    try {
      new Notification(alertItem.title, {
        body: alertItem.message,
        icon: "/static/icon.svg",
        tag: `sensor-alert-${alertItem.metric}-${alertItem.direction}`,
      });
    } catch (_) {}
  }

  function updateBaselineAndAnomalyUI() {
    const cfg = alertConfig || {};
    const base = baselineInfo;
    const hasBase = base && base.sample_count > 0;

    if (baseTempEl) {
      if (hasBase && base.temperature !== null) {
        baseTempEl.textContent = `평상시 ${Number(base.temperature).toFixed(1)}°C (±${Number(cfg.temp_delta || 3).toFixed(1)}° / ${cfg.temp_min}~${cfg.temp_max}°C)`;
      } else {
        baseTempEl.textContent = `정상 범위: ${cfg.temp_min}~${cfg.temp_max}°C`;
      }
    }
    if (baseHumiEl) {
      if (hasBase && base.humidity !== null) {
        baseHumiEl.textContent = `평상시 ${Number(base.humidity).toFixed(1)}% (±${Number(cfg.humi_delta || 12).toFixed(0)}% / ${cfg.humi_min}~${cfg.humi_max}%)`;
      } else {
        baseHumiEl.textContent = `정상 범위: ${cfg.humi_min}~${cfg.humi_max}%`;
      }
    }
    if (basePowerEl) {
      if (hasBase && base.power !== null) {
        basePowerEl.textContent = `평상시 ${Number(base.power).toFixed(1)}W (+${Number(cfg.power_delta_high || 100).toFixed(0)}W / 상한 ${cfg.power_max}W)`;
      } else {
        basePowerEl.textContent = `상한 기준: ${cfg.power_max}W`;
      }
    }
    if (modalBaselineValues) {
      if (hasBase) {
        modalBaselineValues.textContent = `온도 ${Number(base.temperature).toFixed(1)}°C · 습도 ${Number(base.humidity).toFixed(1)}% · 전력 ${Number(base.power).toFixed(1)}W (최근 ${base.sample_count}건 평균)`;
      } else {
        modalBaselineValues.textContent = "수집된 센서 데이터 대기 중...";
      }
    }

    // Reset card states
    const byMetric = {};
    (activeAnomalies || []).forEach((item) => {
      byMetric[item.metric] = item;
    });

    function applyCardState(cardEl, badgeEl, item, highText, lowText) {
      if (!cardEl || !badgeEl) return;
      cardEl.classList.remove("anomaly-high", "anomaly-low");
      badgeEl.classList.remove("badge-high", "badge-low");
      if (!cfg.alerts_enabled) {
        badgeEl.textContent = "알림 꺼짐";
        return;
      }
      if (!item) {
        badgeEl.textContent = "정상";
        return;
      }
      if (item.direction === "high") {
        cardEl.classList.add("anomaly-high");
        badgeEl.classList.add("badge-high");
        badgeEl.textContent = `▲ ${highText}`;
      } else {
        cardEl.classList.add("anomaly-low");
        badgeEl.classList.add("badge-low");
        badgeEl.textContent = `▼ ${lowText}`;
      }
    }

    applyCardState(cardTemp, badgeAlertTemp, byMetric.temperature, "고온 경보", "저온 경보");
    applyCardState(cardHumi, badgeAlertHumi, byMetric.humidity, "고습 경보", "저습 경보");
    applyCardState(cardPower, badgeAlertPower, byMetric.power, "과전력 경보", "저전력 경보");

    // Update top live banner
    if (!liveAlertBanner || !alertBannerTitle || !alertBannerSub) return;
    liveAlertBanner.classList.remove(
      "status-normal",
      "status-paused",
      "status-warning",
      "status-critical"
    );

    if (!cfg.alerts_enabled) {
      liveAlertBanner.classList.add("status-paused");
      alertBannerTitle.textContent = "실시간 이상 알림이 일시 중지되어 있습니다";
      alertBannerSub.textContent = "[🔔 알림 기준 설정]에서 실시간 알림을 다시 활성화할 수 있습니다.";
      return;
    }

    if (activeAnomalies && activeAnomalies.length > 0) {
      const hasCritical = activeAnomalies.some((a) => a.severity === "critical");
      liveAlertBanner.classList.add(hasCritical ? "status-critical" : "status-warning");
      const titles = activeAnomalies.map((a) => a.title).join("  |  ");
      const details = activeAnomalies.map((a) => a.reason).join(" / ");
      alertBannerTitle.textContent = `🚨 실시간 이상 감지 (${activeAnomalies.length}건): ${titles}`;
      alertBannerSub.textContent = details;
    } else {
      liveAlertBanner.classList.add("status-normal");
      const modeLabel =
        cfg.mode === "baseline"
          ? "평상시 대비 급변 감시"
          : cfg.mode === "threshold"
            ? "고정 상·하한 감시"
            : "평상시 평균 + 상·하한 동시 감시";
      alertBannerTitle.textContent = `정상 범위 유지 중 (${modeLabel} 활성)`;
      if (hasBase) {
        alertBannerSub.textContent = `평상시 평균 — 온도 ${Number(base.temperature).toFixed(1)}°C · 습도 ${Number(base.humidity).toFixed(1)}% · 전력 ${Number(base.power).toFixed(1)}W (최근 ${base.sample_count}샘플 기준)`;
      } else {
        alertBannerSub.textContent = `임계 범위 — 온도 ${cfg.temp_min}~${cfg.temp_max}°C · 습도 ${cfg.humi_min}~${cfg.humi_max}% · 전력 최대 ${cfg.power_max}W`;
      }
    }
  }

  function renderAlertHistory() {
    if (!alertLogList) return;
    if (alertCountBadge) {
      alertCountBadge.textContent = `알림 ${alertHistory.length}건`;
    }
    if (!alertHistory.length) {
      alertLogList.innerHTML = `<div class="alert-empty-state">아직 발생한 이상 알림이 없습니다. 온습도나 전력이 평상시보다 너무 높거나 낮아지면 이곳과 우측 상단 팝업으로 즉시 알림이 표시됩니다.</div>`;
      return;
    }
    alertLogList.innerHTML = alertHistory
      .slice(0, 30)
      .map((item) => {
        const sevClass = item.severity === "critical" ? "sev-critical" : "sev-warning";
        const dirClass = item.direction === "high" ? "dir-high" : "dir-low";
        const dirLabel = item.direction === "high" ? "▲ 높음" : "▼ 낮음";
        return `
          <div class="alert-log-item ${sevClass}">
            <div class="alert-log-left">
              <span class="alert-dir-tag ${dirClass}">${dirLabel}</span>
              <span class="alert-log-title">${escapeHtml(item.title)}</span>
              <span class="alert-log-reason">${escapeHtml(item.reason)}</span>
            </div>
            <span class="alert-log-time">${formatTime(item.recorded_at)}</span>
          </div>
        `;
      })
      .join("");
  }

  function handleIncomingNewAlerts(newAlerts) {
    if (!Array.isArray(newAlerts) || !newAlerts.length) return;
    let highestSev = "warning";
    let addedAny = false;

    newAlerts.forEach((item) => {
      if (item.id && seenAlertIds.has(item.id)) return;
      if (item.id) seenAlertIds.add(item.id);
      alertHistory.unshift(item);
      addedAny = true;
      if (item.severity === "critical") highestSev = "critical";
      showToast(item);
      triggerBrowserNotification(item);
    });

    if (addedAny) {
      if (alertHistory.length > 50) alertHistory = alertHistory.slice(0, 50);
      renderAlertHistory();
      playAlertChime(highestSev);
    }
  }

  function populateConfigForm(cfg) {
    if (!cfg) return;
    if (cfgAlertsEnabled) cfgAlertsEnabled.checked = Boolean(cfg.alerts_enabled);
    if (cfgMode) cfgMode.value = cfg.mode || "hybrid";
    if (cfgBaselineWindow) cfgBaselineWindow.value = cfg.baseline_window ?? 60;
    if (cfgCooldownSec) cfgCooldownSec.value = cfg.cooldown_sec ?? 20;
    if (cfgTempMin) cfgTempMin.value = cfg.temp_min ?? 18.0;
    if (cfgTempMax) cfgTempMax.value = cfg.temp_max ?? 34.0;
    if (cfgTempDelta) cfgTempDelta.value = cfg.temp_delta ?? 3.0;
    if (cfgHumiMin) cfgHumiMin.value = cfg.humi_min ?? 20.0;
    if (cfgHumiMax) cfgHumiMax.value = cfg.humi_max ?? 70.0;
    if (cfgHumiDelta) cfgHumiDelta.value = cfg.humi_delta ?? 12.0;
    if (cfgPowerMin) cfgPowerMin.value = cfg.power_min ?? 0.0;
    if (cfgPowerMax) cfgPowerMax.value = cfg.power_max ?? 250.0;
    if (cfgPowerDeltaHigh) cfgPowerDeltaHigh.value = cfg.power_delta_high ?? 100.0;
    if (cfgPowerDeltaLow) cfgPowerDeltaLow.value = cfg.power_delta_low ?? 40.0;
  }

  function openAlertConfigModal() {
    if (!alertConfigModal) return;
    populateConfigForm(alertConfig);
    if (cfgSaveStatus) cfgSaveStatus.textContent = "";
    alertConfigModal.hidden = false;
  }

  function closeAlertConfigModal() {
    if (alertConfigModal) alertConfigModal.hidden = true;
  }

  if (btnAlertModal) btnAlertModal.addEventListener("click", openAlertConfigModal);
  if (btnOpenAlertCfgInline) btnOpenAlertCfgInline.addEventListener("click", openAlertConfigModal);
  if (btnCloseAlertModal) btnCloseAlertModal.addEventListener("click", closeAlertConfigModal);
  if (btnCancelAlertCfg) btnCancelAlertCfg.addEventListener("click", closeAlertConfigModal);
  if (alertConfigModal) {
    alertConfigModal.addEventListener("click", (e) => {
      if (e.target === alertConfigModal) closeAlertConfigModal();
    });
  }

  if (formAlertConfig) {
    formAlertConfig.addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        alerts_enabled: Boolean(cfgAlertsEnabled.checked),
        mode: cfgMode.value,
        baseline_window: Number(cfgBaselineWindow.value) || 60,
        cooldown_sec: Number(cfgCooldownSec.value) || 20,
        temp_min: Number(cfgTempMin.value),
        temp_max: Number(cfgTempMax.value),
        temp_delta: Number(cfgTempDelta.value),
        humi_min: Number(cfgHumiMin.value),
        humi_max: Number(cfgHumiMax.value),
        humi_delta: Number(cfgHumiDelta.value),
        power_min: Number(cfgPowerMin.value),
        power_max: Number(cfgPowerMax.value),
        power_delta_high: Number(cfgPowerDeltaHigh.value),
        power_delta_low: Number(cfgPowerDeltaLow.value),
      };
      try {
        const res = await fetch("/api/alerts/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw new Error("설정 저장 실패");
        const data = await res.json();
        alertConfig = data.config;
        if (data.baseline) baselineInfo = data.baseline;
        activeAnomalies = data.active_anomalies || [];
        updateBaselineAndAnomalyUI();
        renderAllCharts();
        if (cfgSaveStatus) cfgSaveStatus.textContent = "✓ 실시간 반영 완료!";
        setTimeout(closeAlertConfigModal, 650);
      } catch (err) {
        if (cfgSaveStatus) cfgSaveStatus.textContent = "저장 중 오류가 발생했습니다.";
      }
    });
  }

  if (btnCalibrateBaseline) {
    btnCalibrateBaseline.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/alerts/calibrate", { method: "POST" });
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          if (cfgSaveStatus) {
            cfgSaveStatus.textContent = errData.detail || "보정할 센서 데이터가 부족합니다.";
          }
          return;
        }
        const data = await res.json();
        alertConfig = data.config;
        if (data.baseline) baselineInfo = data.baseline;
        activeAnomalies = data.active_anomalies || [];
        populateConfigForm(alertConfig);
        updateBaselineAndAnomalyUI();
        renderAllCharts();
        if (cfgSaveStatus) {
          cfgSaveStatus.textContent = "✓ 현재 평상시 센서 값 기준으로 상·하한이 자동 설정되었습니다!";
        }
      } catch (_) {
        if (cfgSaveStatus) cfgSaveStatus.textContent = "자동 맞춤 요청 실패";
      }
    });
  }

  if (btnClearAlerts) {
    btnClearAlerts.addEventListener("click", async () => {
      try {
        await fetch("/api/alerts/clear", { method: "POST" });
        alertHistory = [];
        seenAlertIds.clear();
        renderAlertHistory();
      } catch (_) {}
    });
  }

  if (btnRunAlertTest && selectAlertTest) {
    btnRunAlertTest.addEventListener("click", async () => {
      ensureAudioContext();
      const scenario = selectAlertTest.value || "temp_high";
      btnRunAlertTest.disabled = true;
      try {
        await fetch("/api/alerts/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ scenario }),
        });
      } catch (err) {
        console.error("Alert test trigger error:", err);
      } finally {
        setTimeout(() => {
          btnRunAlertTest.disabled = false;
        }, 500);
      }
    });
  }

  function resolveBestExternalUrl(info) {
    const host = window.location.hostname;
    const isLocalHost =
      host === "localhost" ||
      host === "127.0.0.1" ||
      host.startsWith("192.168.") ||
      host.startsWith("10.") ||
      host.endsWith(".local");
    if (!isLocalHost && window.location.origin.startsWith("http")) {
      return {
        url: window.location.origin,
        provider: host.endsWith(".ts.net") ? "Tailscale" : "외부 도메인 접속 중",
        isExternal: true,
      };
    }
    if (info && info.public_url) {
      return {
        url: info.public_url,
        provider: info.remote_provider || "외부 터널 활성",
        isExternal: true,
      };
    }
    const fallbackUrl = (info && info.lan_url) || window.location.origin;
    return {
      url: fallbackUrl,
      provider: "내부 Wi-Fi 전용 (외부 터널 미설정)",
      isExternal: false,
    };
  }

  function updateJetsonStatus(info) {
    if (!info) return;
    latestJetsonInfo = info;

    if (jetsonModelEl) {
      const l4t = info.l4t_version ? ` (${info.l4t_version})` : "";
      jetsonModelEl.textContent = `${info.model || "NVIDIA Jetson Orin Nano"}${l4t}`;
    }
    if (jetsonSocTempEl) {
      const tempPart =
        info.soc_temp_c !== null && info.soc_temp_c !== undefined
          ? `${Number(info.soc_temp_c).toFixed(1)} °C`
          : "센서 없음";
      const gpuPart =
        info.gpu_load_pct !== null && info.gpu_load_pct !== undefined
          ? ` · GPU ${Number(info.gpu_load_pct).toFixed(0)}%`
          : "";
      jetsonSocTempEl.textContent = `${tempPart}${gpuPart}`;
    }
    if (jetsonRamEl && info.ram_total_mb) {
      jetsonRamEl.textContent = `${info.ram_used_mb} / ${info.ram_total_mb} MB (${info.ram_pct}%)`;
    }
    if (jetsonLanUrlEl && info.lan_url) {
      jetsonLanUrlEl.textContent = info.lan_url;
    }

    if (jetsonPublicUrlEl) {
      const resolved = resolveBestExternalUrl(info);
      if (resolved.isExternal) {
        jetsonPublicUrlEl.textContent = resolved.url.replace(/^https?:\/\//, "");
        jetsonPublicUrlEl.href = resolved.url;
      } else {
        jetsonPublicUrlEl.textContent = "./setup_remote_access.sh 실행 필요";
        jetsonPublicUrlEl.href = "#";
      }
    }
  }

  function openRemoteModal() {
    if (!remoteModal) return;
    const resolved = resolveBestExternalUrl(latestJetsonInfo);
    if (modalPrimaryUrl) modalPrimaryUrl.value = resolved.url;
    if (modalProviderBadge) modalProviderBadge.textContent = resolved.provider;
    if (remoteQrImg) {
      remoteQrImg.src = `/api/jetson/qr.svg?url=${encodeURIComponent(resolved.url)}`;
    }
    if (modalSetupTip) {
      if (resolved.isExternal) {
        modalSetupTip.innerHTML =
          '🌐 <strong>외부 어디서나 접속 가능!</strong> 스마트폰 카메라로 위 QR 코드를 찍어 접속한 뒤 <strong>"홈 화면에 추가"</strong>를 누르면 전용 앱처럼 바로 열 수 있습니다.';
      } else {
        modalSetupTip.innerHTML =
          "ℹ️ 현재 같은 공유기(Wi-Fi) 주소만 활성화되어 있습니다. LTE/5G 외부에서도 접속하려면 Jetson 터미널에서 <code>./setup_remote_access.sh</code>를 1회 실행해 주세요.";
      }
    }
    if (btnShareUrl && navigator.share) {
      btnShareUrl.hidden = false;
    }
    remoteModal.hidden = false;
  }

  if (btnRemoteModal) {
    btnRemoteModal.addEventListener("click", openRemoteModal);
  }
  if (jetsonPublicUrlEl) {
    jetsonPublicUrlEl.addEventListener("click", (e) => {
      if (jetsonPublicUrlEl.getAttribute("href") === "#") {
        e.preventDefault();
        openRemoteModal();
      }
    });
  }
  if (btnCloseModal && remoteModal) {
    btnCloseModal.addEventListener("click", () => {
      remoteModal.hidden = true;
    });
    remoteModal.addEventListener("click", (e) => {
      if (e.target === remoteModal) remoteModal.hidden = true;
    });
  }
  if (btnCopyUrl && modalPrimaryUrl) {
    btnCopyUrl.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(modalPrimaryUrl.value);
        btnCopyUrl.textContent = "복사됨!";
        setTimeout(() => {
          btnCopyUrl.textContent = "복사";
        }, 1600);
      } catch (_) {
        modalPrimaryUrl.select();
        document.execCommand("copy");
      }
    });
  }
  if (btnShareUrl && modalPrimaryUrl) {
    btnShareUrl.addEventListener("click", async () => {
      if (navigator.share) {
        try {
          await navigator.share({
            title: "Jetson 아두이노 센서 실시간 관제",
            url: modalPrimaryUrl.value,
          });
        } catch (_) {}
      }
    });
  }

  function updateLatestCard(reading) {
    if (!reading) return;
    valTemp.textContent = Number(reading.temperature).toFixed(2);
    valHumi.textContent = Number(reading.humidity).toFixed(2);
    valCurrent.textContent = Number(reading.current).toFixed(2);
    valPower.textContent = Number(reading.power).toFixed(2);

    const isMotion = Number(reading.motion) === 1;
    valMotionPill.textContent = isMotion ? "감지됨 (1)" : "대기 중 (0)";
    valMotionPill.classList.toggle("detected", isMotion);
    statMotionRaw.textContent = `플래그: ${isMotion ? 1 : 0}`;

    deviceIdTag.textContent = reading.device_id || "jetson-orin-nano-01";
    lastUpdatedTag.textContent = `최근 수신: ${formatTime(reading.recorded_at)}`;
  }

  function updateStats(stats) {
    if (!stats || !stats.total_samples) return;
    totalSamplesBadge.textContent = `총 ${stats.total_samples}건 수신`;

    if (stats.min_temperature !== null && stats.max_temperature !== null) {
      statTempMinMax.textContent = `최저 ${Number(stats.min_temperature).toFixed(1)} / 최고 ${Number(stats.max_temperature).toFixed(1)}`;
      statTempAvg.textContent = `평균 ${Number(stats.avg_temperature).toFixed(1)}°C`;
    }
    if (stats.min_humidity !== null && stats.max_humidity !== null) {
      statHumiMinMax.textContent = `최저 ${Number(stats.min_humidity).toFixed(1)} / 최고 ${Number(stats.max_humidity).toFixed(1)}`;
      statHumiAvg.textContent = `평균 ${Number(stats.avg_humidity).toFixed(1)}%`;
    }
    if (stats.motion_events !== null && stats.motion_events !== undefined) {
      statMotionCount.textContent = `누적 감지 ${stats.motion_events}회`;
    }
    if (stats.max_current !== null) {
      statCurrentMax.textContent = `최대 ${Number(stats.max_current).toFixed(2)} A`;
    }
    if (stats.max_power !== null) {
      statPowerMax.textContent = `피크 ${Number(stats.max_power).toFixed(1)} W`;
    }
    if (stats.estimated_wh !== null && stats.estimated_wh !== undefined) {
      statEnergyWh.textContent = `누적 ${Number(stats.estimated_wh).toFixed(2)} Wh`;
    }
  }

  function renderSerialConsole() {
    if (!historyData.length) return;
    const recent = historyData.slice(-25).reverse();
    serialConsoleList.innerHTML = recent
      .map((item) => {
        const timeStr = formatTime(item.recorded_at);
        const rawCsv =
          item.raw ||
          `${Number(item.temperature).toFixed(2)},${Number(item.humidity).toFixed(2)},${item.motion},${Number(item.current).toFixed(2)},${Number(item.power).toFixed(2)}`;
        const motionBadge = Number(item.motion) === 1 ? "모션:감지(1)" : "모션:없음(0)";
        return `<div class="serial-line">
          <span class="serial-time">${timeStr}</span>
          <span class="serial-raw">${escapeHtml(rawCsv)}</span>
          <span class="serial-parsed">${Number(item.temperature).toFixed(1)}°C · ${Number(item.humidity).toFixed(0)}% · ${motionBadge} · ${Number(item.power).toFixed(0)}W</span>
        </div>`;
      })
      .join("");
  }

  function isPointTempAnomaly(t) {
    if (!alertConfig || !alertConfig.alerts_enabled) return false;
    const mode = alertConfig.mode || "hybrid";
    if (mode !== "baseline" && (t > alertConfig.temp_max || t < alertConfig.temp_min)) {
      return true;
    }
    if (
      mode !== "threshold" &&
      baselineInfo &&
      baselineInfo.ready &&
      baselineInfo.temperature !== null &&
      Math.abs(t - baselineInfo.temperature) >= alertConfig.temp_delta
    ) {
      return true;
    }
    return false;
  }

  function isPointHumiAnomaly(h) {
    if (!alertConfig || !alertConfig.alerts_enabled) return false;
    const mode = alertConfig.mode || "hybrid";
    if (mode !== "baseline" && (h > alertConfig.humi_max || h < alertConfig.humi_min)) {
      return true;
    }
    if (
      mode !== "threshold" &&
      baselineInfo &&
      baselineInfo.ready &&
      baselineInfo.humidity !== null &&
      Math.abs(h - baselineInfo.humidity) >= alertConfig.humi_delta
    ) {
      return true;
    }
    return false;
  }

  function isPointPowerAnomaly(p) {
    if (!alertConfig || !alertConfig.alerts_enabled) return false;
    const mode = alertConfig.mode || "hybrid";
    if (
      mode !== "baseline" &&
      (p > alertConfig.power_max || (alertConfig.power_min > 0 && p < alertConfig.power_min))
    ) {
      return true;
    }
    if (
      mode !== "threshold" &&
      baselineInfo &&
      baselineInfo.ready &&
      baselineInfo.power !== null
    ) {
      if (p - baselineInfo.power >= alertConfig.power_delta_high) return true;
      if (baselineInfo.power >= 25 && baselineInfo.power - p >= alertConfig.power_delta_low) {
        return true;
      }
    }
    return false;
  }

  function setupHiDPICanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(300, Math.floor(rect.width * dpr));
    canvas.height = Math.max(180, Math.floor(rect.height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  function drawClimateChart() {
    if (!climateCanvas) return;
    const { ctx, width, height } = setupHiDPICanvas(climateCanvas);
    ctx.clearRect(0, 0, width, height);

    const padLeft = 42;
    const padRight = 42;
    const padTop = 16;
    const padBottom = 28;
    const plotW = Math.max(10, width - padLeft - padRight);
    const plotH = Math.max(10, height - padTop - padBottom);

    if (!historyData.length) {
      ctx.fillStyle = "hsl(215, 12%, 58%)";
      ctx.font = "13px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("수신된 온습도 데이터가 없습니다", width / 2, height / 2);
      return;
    }

    const temps = historyData.map((d) => Number(d.temperature));
    const humis = historyData.map((d) => Number(d.humidity));

    const minTemp = Math.floor(Math.min(...temps, 18) - 2);
    const maxTemp = Math.ceil(Math.max(...temps, 32) + 2);
    const minHumi = Math.max(0, Math.floor(Math.min(...humis, 25) - 5));
    const maxHumi = Math.min(100, Math.ceil(Math.max(...humis, 65) + 5));

    ctx.strokeStyle = "hsl(214, 18%, 91%)";
    ctx.lineWidth = 1;
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const y = padTop + (plotH / steps) * i;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();

      const tVal = maxTemp - ((maxTemp - minTemp) / steps) * i;
      ctx.fillStyle = "hsl(14, 72%, 44%)";
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${tVal.toFixed(0)}°`, padLeft - 6, y + 4);

      const hVal = maxHumi - ((maxHumi - minHumi) / steps) * i;
      ctx.fillStyle = "hsl(204, 76%, 40%)";
      ctx.textAlign = "left";
      ctx.fillText(`${hVal.toFixed(0)}%`, padLeft + plotW + 6, y + 4);
    }

    const count = historyData.length;
    const getX = (idx) =>
      count === 1 ? padLeft + plotW / 2 : padLeft + (idx / (count - 1)) * plotW;
    const getTempY = (v) =>
      padTop + plotH - ((v - minTemp) / Math.max(1, maxTemp - minTemp)) * plotH;
    const getHumiY = (v) =>
      padTop + plotH - ((v - minHumi) / Math.max(1, maxHumi - minHumi)) * plotH;

    // Draw dashed baseline reference for temperature if available
    if (baselineInfo && baselineInfo.temperature !== null) {
      const by = getTempY(Number(baselineInfo.temperature));
      if (by >= padTop && by <= padTop + plotH) {
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "hsla(14, 82%, 52%, 0.4)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(padLeft, by);
        ctx.lineTo(padLeft + plotW, by);
        ctx.stroke();
        ctx.restore();
      }
    }

    ctx.strokeStyle = "hsl(204, 86%, 44%)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    historyData.forEach((d, idx) => {
      const x = getX(idx);
      const y = getHumiY(Number(d.humidity));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.strokeStyle = "hsl(14, 82%, 52%)";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    historyData.forEach((d, idx) => {
      const x = getX(idx);
      const y = getTempY(Number(d.temperature));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Mark anomalous points on chart
    historyData.forEach((d, idx) => {
      const x = getX(idx);
      const t = Number(d.temperature);
      const h = Number(d.humidity);
      if (isPointTempAnomaly(t)) {
        const y = getTempY(t);
        ctx.fillStyle = "hsl(0, 82%, 50%)";
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (isPointHumiAnomaly(h)) {
        const y = getHumiY(h);
        ctx.fillStyle = "hsl(204, 90%, 36%)";
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    ctx.fillStyle = "hsl(215, 12%, 55%)";
    ctx.font = "10.5px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    const labelIndices = [0, Math.floor(count / 2), count - 1];
    const used = new Set();
    labelIndices.forEach((idx) => {
      if (idx >= 0 && idx < count && !used.has(idx)) {
        used.add(idx);
        ctx.fillText(formatTime(historyData[idx].recorded_at), getX(idx), height - 8);
      }
    });
  }

  function drawPowerChart() {
    if (!powerCanvas) return;
    const { ctx, width, height } = setupHiDPICanvas(powerCanvas);
    ctx.clearRect(0, 0, width, height);

    const padLeft = 46;
    const padRight = 20;
    const padTop = 16;
    const padBottom = 28;
    const plotW = Math.max(10, width - padLeft - padRight);
    const plotH = Math.max(10, height - padTop - padBottom);

    if (!historyData.length) {
      ctx.fillStyle = "hsl(215, 12%, 58%)";
      ctx.font = "13px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("수신된 전력 데이터가 없습니다", width / 2, height / 2);
      return;
    }

    const powers = historyData.map((d) => Number(d.power));
    const maxPower = Math.max(350, Math.ceil(Math.max(...powers) * 1.15));

    ctx.strokeStyle = "hsl(214, 18%, 91%)";
    ctx.lineWidth = 1;
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const y = padTop + (plotH / steps) * i;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();

      const pVal = maxPower - (maxPower / steps) * i;
      ctx.fillStyle = "hsl(215, 15%, 42%)";
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${pVal.toFixed(0)}W`, padLeft - 6, y + 4);
    }

    const count = historyData.length;
    const getX = (idx) =>
      count === 1 ? padLeft + plotW / 2 : padLeft + (idx / (count - 1)) * plotW;
    const getPowerY = (v) => padTop + plotH - (v / Math.max(1, maxPower)) * plotH;

    // Draw dashed power upper threshold line
    if (alertConfig && alertConfig.power_max && alertConfig.power_max <= maxPower) {
      const py = getPowerY(Number(alertConfig.power_max));
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "hsla(0, 78%, 52%, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(padLeft, py);
      ctx.lineTo(padLeft + plotW, py);
      ctx.stroke();
      ctx.restore();
    }

    ctx.fillStyle = "hsla(36, 90%, 46%, 0.12)";
    ctx.beginPath();
    historyData.forEach((d, idx) => {
      const x = getX(idx);
      const y = getPowerY(Number(d.power));
      if (idx === 0) {
        ctx.moveTo(x, padTop + plotH);
        ctx.lineTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.lineTo(getX(count - 1), padTop + plotH);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = "hsl(36, 90%, 46%)";
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    historyData.forEach((d, idx) => {
      const x = getX(idx);
      const y = getPowerY(Number(d.power));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    historyData.forEach((d, idx) => {
      const x = getX(idx);
      const p = Number(d.power);
      const y = getPowerY(p);
      if (Number(d.motion) === 1) {
        ctx.fillStyle = "hsl(152, 68%, 36%)";
        ctx.beginPath();
        ctx.arc(x, y, 4.2, 0, Math.PI * 2);
        ctx.fill();
      }
      if (isPointPowerAnomaly(p) || d.source === "alert-test") {
        ctx.strokeStyle = "hsl(0, 82%, 50%)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, 5.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    });

    ctx.fillStyle = "hsl(215, 12%, 55%)";
    ctx.font = "10.5px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    const labelIndices = [0, Math.floor(count / 2), count - 1];
    const used = new Set();
    labelIndices.forEach((idx) => {
      if (idx >= 0 && idx < count && !used.has(idx)) {
        used.add(idx);
        ctx.fillText(formatTime(historyData[idx].recorded_at), getX(idx), height - 8);
      }
    });
  }

  // ==========================================================================
  // Motion-Triggered Live Camera & Auto-Snapshot Controller
  // ==========================================================================
  let cameraState = null;
  let streamAttached = false;

  const cameraShellCard = document.getElementById("camera-shell-card");
  const camStatusPill = document.getElementById("cam-status-pill");
  const camYoloBadge = document.getElementById("cam-yolo-badge");
  const camDeviceTag = document.getElementById("cam-device-tag");
  const camTriggerStat = document.getElementById("cam-trigger-stat");
  const camAutoMotionInput = document.getElementById("cam-auto-motion");
  const camYoloToggle = document.getElementById("cam-yolo-toggle");
  const camConfSelect = document.getElementById("cam-conf-select");
  const camHoldSelect = document.getElementById("cam-hold-select");
  const btnCamToggle = document.getElementById("btn-cam-toggle");
  const btnCamSnapshot = document.getElementById("btn-cam-snapshot");
  const btnCamQuickStart = document.getElementById("btn-cam-quick-start");

  const camViewport = document.getElementById("cam-viewport");
  const camLiveImg = document.getElementById("cam-live-img");
  const camHudTop = document.getElementById("cam-hud-top");
  const camHudLabel = document.getElementById("cam-hud-label");
  const camPersonBanner = document.getElementById("cam-person-banner");
  const camPersonBannerText = document.getElementById("cam-person-banner-text");
  const btnCamFullscreen = document.getElementById("btn-cam-fullscreen");
  const camStandbyBox = document.getElementById("cam-standby-box");
  const camStandbyTitle = document.getElementById("cam-standby-title");
  const camStandbyDesc = document.getElementById("cam-standby-desc");

  const personDetectCard = document.getElementById("person-detect-card");
  const personStatusHeadline = document.getElementById("person-status-headline");
  const personCountNum = document.getElementById("person-count-num");
  const personTagsList = document.getElementById("person-tags-list");
  const personYoloPerf = document.getElementById("person-yolo-perf");
  const personPeakStat = document.getElementById("person-peak-stat");

  const camLastMotionLabel = document.getElementById("cam-last-motion-label");
  const camSnapshotsGrid = document.getElementById("cam-snapshots-grid");

  const snapModal = document.getElementById("snapshot-preview-modal");
  const snapModalImg = document.getElementById("snap-modal-img");
  const snapModalMeta = document.getElementById("snap-modal-meta");
  const snapModalDownload = document.getElementById("snap-modal-download");
  const btnCloseSnapModal = document.getElementById("btn-close-snap-modal");

  function updateCameraUI(cam, justActivated = false) {
    if (!cam) return;
    cameraState = cam;

    if (camYoloBadge) {
      const backendShort =
        cam.yolo_backend && cam.yolo_backend.includes("TensorRT")
          ? "TensorRT FP16"
          : "CUDA Tensor Core FP16";
      const msPart = cam.yolo_infer_ms ? ` · ${Number(cam.yolo_infer_ms).toFixed(1)}ms` : "";
      camYoloBadge.textContent = `YOLO26n · ${backendShort}${msPart}`;
    }
    if (camDeviceTag) {
      camDeviceTag.textContent = `${cam.device_name || "Jetson Camera"} · ${cam.resolution || "1280x720"}`;
    }
    if (camTriggerStat) {
      camTriggerStat.textContent = `모션 자동 기동 ${cam.motion_trigger_count || 0}회`;
    }
    if (camLastMotionLabel) {
      camLastMotionLabel.textContent = cam.last_person_at
        ? `최근 사람 감지: ${formatTime(cam.last_person_at)}`
        : cam.last_motion_at
          ? `최근 모션: ${formatTime(cam.last_motion_at)}`
          : "최근 감지: 대기 중";
    }
    if (camAutoMotionInput) {
      camAutoMotionInput.checked = Boolean(cam.auto_motion_enabled);
    }
    if (camYoloToggle && cam.yolo_enabled !== undefined) {
      camYoloToggle.checked = Boolean(cam.yolo_enabled);
    }
    if (camConfSelect && cam.person_conf_threshold !== undefined) {
      const cStr = Number(cam.person_conf_threshold).toFixed(2);
      if (["0.25", "0.36", "0.50"].includes(cStr)) {
        camConfSelect.value = cStr;
      }
    }
    if (camHoldSelect) {
      if (cam.always_on) {
        camHoldSelect.value = "always";
      } else if ([15, 30, 60, 180].includes(Number(cam.hold_seconds))) {
        camHoldSelect.value = String(cam.hold_seconds);
      }
    }

    const running = Boolean(cam.is_running);
    const pCount = Number(cam.person_count || 0);
    const dets = Array.isArray(cam.person_detections) ? cam.person_detections : [];

    if (cameraShellCard) {
      cameraShellCard.classList.toggle("cam-active", running);
    }

    // Update right-side Multi-Person Status Card
    if (personDetectCard) {
      personDetectCard.classList.toggle("has-person", running && pCount > 0);
    }
    if (personCountNum) {
      personCountNum.textContent = String(running ? pCount : 0);
    }
    if (personStatusHeadline) {
      if (!running) {
        personStatusHeadline.textContent = "카메라 대기 중 (절전 상태)";
      } else if (!cam.yolo_enabled) {
        personStatusHeadline.textContent = "YOLO26n 사람 감지 꺼짐";
      } else if (pCount > 0) {
        personStatusHeadline.textContent = `🚶 사람 감지됨! (현재 ${pCount}명 포착 중)`;
      } else {
        personStatusHeadline.textContent = "🔍 화면 내 사람 없음 (실시간 탐색 중)";
      }
    }
    if (personTagsList) {
      if (running && pCount > 0 && dets.length > 0) {
        personTagsList.innerHTML = dets
          .map(
            (d, i) =>
              `<span class="person-chip">사람 #${d.slot || i + 1} · ${Math.round(Number(d.conf) * 100)}%</span>`
          )
          .join("");
      } else {
        personTagsList.innerHTML = `<span class="person-chip muted">${running ? "감지된 사람 없음 (0명)" : "모션 감지 시 자동 스캔"}</span>`;
      }
    }
    if (personYoloPerf) {
      personYoloPerf.textContent = cam.yolo_infer_ms
        ? `${cam.yolo_backend || "Orin GPU"} · ${cam.yolo_infer_ms}ms (${cam.yolo_fps} FPS급)`
        : cam.yolo_backend || "YOLO26n 준비 완료";
    }
    if (personPeakStat) {
      personPeakStat.textContent = `최대 동시 ${cam.peak_person_count || 0}명`;
    }

    if (running) {
      const remText =
        cam.always_on || cam.remaining_seconds < 0
          ? "상시 스트리밍"
          : `유지 ${cam.remaining_seconds}초`;
      const pPillPart = pCount > 0 ? ` · 🚶 사람 ${pCount}명 감지됨` : "";

      if (camStatusPill) {
        camStatusPill.className = "cam-live-pill live";
        camStatusPill.textContent = `🔴 LIVE (${remText})${pPillPart}`;
      }
      if (camHudLabel) {
        camHudLabel.textContent = `LIVE · ${cam.device_name || "Camera"} · ${remText}`;
      }
      if (camPersonBanner && camPersonBannerText) {
        camPersonBanner.hidden = !cam.yolo_enabled;
        camPersonBanner.classList.toggle("detected", pCount > 0);
        camPersonBanner.classList.toggle("none", pCount === 0);
        camPersonBannerText.textContent =
          pCount > 0
            ? `🚶 사람 감지됨: 현재 ${pCount}명 확인됨!`
            : "카메라 내 사람 없음 (0명 탐색 중)";
      }
      if (btnCamToggle) {
        btnCamToggle.textContent = "⏹ 카메라 끄기";
      }

      if (!streamAttached && camLiveImg) {
        camLiveImg.src = `/api/camera/stream.mjpg?ts=${Date.now()}`;
        camLiveImg.hidden = false;
        if (camHudTop) camHudTop.hidden = false;
        if (btnCamFullscreen) btnCamFullscreen.hidden = false;
        if (camStandbyBox) camStandbyBox.hidden = true;
        streamAttached = true;
      }
    } else {
      if (camStatusPill) {
        camStatusPill.className = "cam-live-pill standby";
        camStatusPill.textContent = cam.auto_motion_enabled
          ? "⚪ 모션 대기 중 (절전 모드)"
          : "⏸ 모션 자동 실행 꺼짐";
      }
      if (camPersonBanner) camPersonBanner.hidden = true;
      if (btnCamToggle) {
        btnCamToggle.textContent = "📹 카메라 켜기";
      }
      if (camStandbyTitle && camStandbyDesc) {
        if (cam.last_error) {
          camStandbyTitle.textContent = "카메라 연결 확인 필요";
          camStandbyDesc.textContent = cam.last_error;
        } else if (cam.auto_motion_enabled) {
          camStandbyTitle.textContent = "움직임 감지 대기 중 (카메라 절전 상태)";
          camStandbyDesc.innerHTML =
            "HC-SR505 센서에서 움직임(<code>motion = 1</code>)이 감지되면 자동으로 카메라와 <strong>YOLO26n 다중 사람 감지</strong>가 실행됩니다.";
        } else {
          camStandbyTitle.textContent = "카메라 대기 중 (모션 자동 실행 해제됨)";
          camStandbyDesc.textContent =
            "우측 상단 [📹 카메라 켜기] 버튼을 누르거나 [모션 자동 실행]을 켜 주세요.";
        }
      }

      if (streamAttached && camLiveImg) {
        camLiveImg.removeAttribute("src");
        camLiveImg.hidden = true;
        if (camHudTop) camHudTop.hidden = true;
        if (btnCamFullscreen) btnCamFullscreen.hidden = true;
        if (camStandbyBox) camStandbyBox.hidden = false;
        streamAttached = false;
      }
    }

    renderCameraSnapshots(cam.snapshots || []);
    updateFaceRecognitionUI(cam);

    if (justActivated) {
      showToast({
        title: "📹 모션 감지 — YOLO26n 사람 감지 카메라 가동!",
        message: `${cam.device_name || "Jetson 카메라"}에서 실시간 다중 사람(Person) 감지를 시작했습니다.`,
        severity: "warning",
        recorded_at: new Date().toISOString(),
      });
      setTimeout(fetchCameraStatus, 1400);
    }
  }

  // ==========================================================================
  // Face Recognition (Continuous Burst Enrollment + Welcome / Intruder UI)
  // ==========================================================================
  const camFaceBanner = document.getElementById("cam-face-banner");
  const camFaceBannerText = document.getElementById("cam-face-banner-text");
  const formFaceEnroll = document.getElementById("form-face-enroll");
  const inputFaceName = document.getElementById("input-face-name");
  const selectFaceCount = document.getElementById("select-face-count");
  const btnStartFaceEnroll = document.getElementById("btn-start-face-enroll");
  const btnCancelFaceEnroll = document.getElementById("btn-cancel-face-enroll");
  const faceEnrollProgressWrap = document.getElementById("face-enroll-progress-wrap");
  const faceProgressMsg = document.getElementById("face-progress-msg");
  const faceProgressCount = document.getElementById("face-progress-count");
  const faceProgressFill = document.getElementById("face-progress-fill");
  const registeredFacesList = document.getElementById("registered-faces-list");

  const intruderPopupModal = document.getElementById("intruder-popup-modal");
  const intruderPopupTitle = document.getElementById("intruder-popup-title");
  const intruderPopupMsg = document.getElementById("intruder-popup-msg");
  const intruderPopupImg = document.getElementById("intruder-popup-img");
  const intruderPopupTime = document.getElementById("intruder-popup-time");
  const btnCloseIntruderPopup = document.getElementById("btn-close-intruder-popup");
  const btnIntruderCloseOk = document.getElementById("btn-intruder-close-ok");
  const btnIntruderGotoCam = document.getElementById("btn-intruder-goto-cam");

  function playWelcomeChime() {
    if (!soundEnabled) return;
    try {
      const ctx = ensureAudioContext();
      if (!ctx) return;
      const now = ctx.currentTime;
      [523.25, 659.25, 783.99].forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + idx * 0.11);
        gain.gain.setValueAtTime(0.0001, now + idx * 0.11);
        gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.11 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.11 + 0.16);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.11);
        osc.stop(now + idx * 0.11 + 0.18);
      });
    } catch (_) {}
  }

  function playIntruderAlarm() {
    if (!soundEnabled) return;
    try {
      const ctx = ensureAudioContext();
      if (!ctx) return;
      const now = ctx.currentTime;
      [987.77, 739.99, 987.77, 739.99].forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(freq, now + idx * 0.14);
        gain.gain.setValueAtTime(0.0001, now + idx * 0.14);
        gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.14 + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.14 + 0.13);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.14);
        osc.stop(now + idx * 0.14 + 0.14);
      });
    } catch (_) {}
  }

  function updateFaceRecognitionUI(cam) {
    if (!cam) return;
    const faceSys = cam.face_system || {};
    const enroll = faceSys.enrollment || {};
    const users = Array.isArray(faceSys.users) ? faceSys.users : [];
    const recNames = Array.isArray(cam.recognized_names) ? cam.recognized_names : [];
    const intruder = Boolean(cam.intruder_detected);
    const running = Boolean(cam.is_running);

    // 1. Update on-video Welcome / Intruder / Enrollment overlay banner
    if (camFaceBanner && camFaceBannerText) {
      camFaceBanner.classList.remove("welcome", "intruder", "enrolling");
      if (!running) {
        camFaceBanner.hidden = true;
      } else if (enroll.active) {
        camFaceBanner.hidden = false;
        camFaceBanner.classList.add("enrolling");
        camFaceBannerText.textContent = `📸 '${enroll.name}'님 연속 촬영 중 (${enroll.captured}/${enroll.target}장)`;
      } else if (intruder) {
        camFaceBanner.hidden = false;
        camFaceBanner.classList.add("intruder");
        camFaceBannerText.textContent = `🚨 침입자 경고! 미등록 얼굴 ${cam.unknown_face_count || 1}명 감지됨!`;
      } else if (recNames.length > 0) {
        camFaceBanner.hidden = false;
        camFaceBanner.classList.add("welcome");
        camFaceBannerText.textContent = `🎉 환영합니다, ${recNames.join(", ")}님!`;
      } else {
        camFaceBanner.hidden = true;
      }
    }

    // 2. Update enrollment progress bar & buttons
    if (faceEnrollProgressWrap) {
      faceEnrollProgressWrap.hidden = !enroll.active;
      if (enroll.active) {
        const cap = Number(enroll.captured || 0);
        const tgt = Math.max(1, Number(enroll.target || 12));
        const pct = Math.min(100, Math.round((cap / tgt) * 100));
        if (faceProgressMsg) faceProgressMsg.textContent = enroll.message || "연속 촬영 중...";
        if (faceProgressCount) faceProgressCount.textContent = `${cap} / ${tgt}장`;
        if (faceProgressFill) faceProgressFill.style.width = `${pct}%`;
      }
    }
    if (btnStartFaceEnroll) btnStartFaceEnroll.disabled = Boolean(enroll.active);
    if (btnCancelFaceEnroll) btnCancelFaceEnroll.hidden = !enroll.active;

    // 3. Render registered user cards
    if (registeredFacesList) {
      if (!users.length) {
        registeredFacesList.innerHTML = `<div class="face-empty-hint">등록된 사용자가 아직 없습니다. 위 입력창에 이름을 넣고 [📸 연속 촬영 등록 시작]을 눌러 첫 얼굴을 학습시켜 보세요.</div>`;
      } else {
        registeredFacesList.innerHTML = users
          .map((u) => {
            const isWelcomed = running && recNames.includes(u.name);
            const avatarSrc = u.avatar_url ? `${u.avatar_url}?t=${encodeURIComponent(u.sample_count)}` : "/static/icon.svg";
            return `
              <div class="face-user-card${isWelcomed ? " active-welcome" : ""}">
                <img class="face-user-avatar" src="${escapeHtml(avatarSrc)}" alt="${escapeHtml(u.name)}" />
                <div class="face-user-info">
                  <span class="face-user-name">${escapeHtml(u.name)}${isWelcomed ? " · 🎉 환영!" : ""}</span>
                  <span class="face-user-meta">${u.sample_count}장 학습됨</span>
                </div>
                <button type="button" class="btn-face-del" data-uid="${escapeHtml(u.id)}" data-uname="${escapeHtml(u.name)}" title="등록 삭제">✕</button>
              </div>
            `;
          })
          .join("");

        registeredFacesList.querySelectorAll(".btn-face-del").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const uid = btn.getAttribute("data-uid");
            const uname = btn.getAttribute("data-uname") || "사용자";
            if (!uid) return;
            try {
              const res = await fetch(`/api/faces/${encodeURIComponent(uid)}`, { method: "DELETE" });
              if (res.ok) {
                const data = await res.json();
                if (data.camera) updateCameraUI(data.camera, false);
                showToast({
                  title: "등록 얼굴 삭제 완료",
                  message: `'${uname}'님의 학습 데이터가 삭제되었습니다.`,
                  severity: "warning",
                  recorded_at: new Date().toISOString(),
                });
              }
            } catch (_) {}
          });
        });
      }
    }
  }

  function handleFaceEvent(ev) {
    if (!ev || !ev.kind) return;
    if (ev.kind === "welcome") {
      playWelcomeChime();
      showToast({
        title: ev.title || "🎉 환영합니다!",
        message: ev.message || "등록된 사용자가 카메라에서 확인되었습니다.",
        severity: "warning",
        recorded_at: ev.recorded_at || new Date().toISOString(),
      });
    } else if (ev.kind === "intruder") {
      playIntruderAlarm();
      showToast({
        title: ev.title || "🚨 침입자 경고!",
        message: ev.message || "학습되지 않은 얼굴이 감지되었습니다!",
        severity: "critical",
        recorded_at: ev.recorded_at || new Date().toISOString(),
      });
      triggerBrowserNotification({
        title: ev.title || "🚨 침입자 경고!",
        message: ev.message || "학습되지 않은 얼굴이 카메라에 포착되었습니다!",
        metric: "face",
        direction: "intruder",
      });
      if (intruderPopupModal) {
        if (intruderPopupTitle) intruderPopupTitle.textContent = ev.title || "🚨 침입자 경고! 미등록 얼굴이 감지되었습니다!";
        if (intruderPopupMsg) intruderPopupMsg.textContent = ev.message || "학습되지 않은 낯선 사람의 얼굴이 포착되었습니다.";
        if (intruderPopupTime) intruderPopupTime.textContent = `감지 시각: ${formatTime(ev.recorded_at)}`;
        if (intruderPopupImg) intruderPopupImg.src = `/api/camera/frame.jpg?ts=${Date.now()}`;
        intruderPopupModal.hidden = false;
      }
    } else if (ev.kind === "enrollment_completed") {
      playWelcomeChime();
      const user = ev.enrollment && ev.enrollment.completed_user;
      if (inputFaceName) inputFaceName.value = "";
      showToast({
        title: "✅ 얼굴 연속 촬영 학습 완료!",
        message: user
          ? `'${user.name}'님 (${user.sample_count}장) 등록 완료! 이제 카메라에 비추면 환영 메시지가 표시됩니다.`
          : "얼굴 학습이 완료되었습니다!",
        severity: "warning",
        recorded_at: ev.recorded_at || new Date().toISOString(),
      });
    }
  }

  function closeIntruderPopup() {
    if (intruderPopupModal) intruderPopupModal.hidden = true;
  }

  if (btnCloseIntruderPopup) btnCloseIntruderPopup.addEventListener("click", closeIntruderPopup);
  if (btnIntruderCloseOk) btnIntruderCloseOk.addEventListener("click", closeIntruderPopup);
  if (intruderPopupModal) {
    intruderPopupModal.addEventListener("click", (e) => {
      if (e.target === intruderPopupModal) closeIntruderPopup();
    });
  }
  if (btnIntruderGotoCam) {
    btnIntruderGotoCam.addEventListener("click", () => {
      closeIntruderPopup();
      const sec = document.getElementById("camera-section");
      if (sec) sec.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }

  if (formFaceEnroll && inputFaceName) {
    formFaceEnroll.addEventListener("submit", async (e) => {
      e.preventDefault();
      ensureAudioContext();
      const name = inputFaceName.value.trim();
      if (!name) return;
      const targetCount = selectFaceCount ? Number(selectFaceCount.value) || 12 : 12;
      try {
        const res = await fetch("/api/faces/enroll/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, target_count: targetCount }),
        });
        if (res.ok) {
          const data = await res.json();
          streamAttached = false;
          if (data.camera) updateCameraUI(data.camera, false);
        }
      } catch (err) {
        console.error("Failed to start face enrollment:", err);
      }
    });
  }

  if (btnCancelFaceEnroll) {
    btnCancelFaceEnroll.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/faces/enroll/cancel", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          if (data.camera) updateCameraUI(data.camera, false);
        }
      } catch (_) {}
    });
  }

  function renderCameraSnapshots(snaps) {
    if (!camSnapshotsGrid) return;
    if (!Array.isArray(snaps) || !snaps.length) {
      camSnapshotsGrid.innerHTML = `<div class="cam-snap-empty">움직임이 감지되면 자동 촬영된 스냅샷 사진이 여기에 표시됩니다.</div>`;
      return;
    }
    camSnapshotsGrid.innerHTML = snaps
      .map(
        (s) => `
        <div class="cam-snap-item" data-url="${escapeHtml(s.url)}" data-meta="${escapeHtml(s.kind)} · ${formatTime(s.captured_at)}">
          <img src="${escapeHtml(s.url)}" loading="lazy" alt="${escapeHtml(s.filename)}" />
          <div class="cam-snap-caption">
            <span>${escapeHtml(s.kind)}</span>
            <span>${formatTime(s.captured_at)}</span>
          </div>
        </div>
      `
      )
      .join("");

    camSnapshotsGrid.querySelectorAll(".cam-snap-item").forEach((el) => {
      el.addEventListener("click", () => {
        const url = el.getAttribute("data-url");
        const meta = el.getAttribute("data-meta") || "";
        if (snapModal && snapModalImg) {
          snapModalImg.src = url;
          if (snapModalMeta) snapModalMeta.textContent = meta;
          if (snapModalDownload) snapModalDownload.href = url;
          snapModal.hidden = false;
        }
      });
    });
  }

  if (btnCloseSnapModal && snapModal) {
    btnCloseSnapModal.addEventListener("click", () => {
      snapModal.hidden = true;
    });
    snapModal.addEventListener("click", (e) => {
      if (e.target === snapModal) snapModal.hidden = true;
    });
  }

  if (camLiveImg) {
    camLiveImg.addEventListener("error", () => {
      if (cameraState && cameraState.is_running) {
        setTimeout(() => {
          if (cameraState && cameraState.is_running && camLiveImg) {
            camLiveImg.src = `/api/camera/stream.mjpg?ts=${Date.now()}`;
          }
        }, 1200);
      } else {
        streamAttached = false;
      }
    });
  }

  async function fetchCameraStatus() {
    try {
      const res = await fetch("/api/camera/status");
      if (!res.ok) return;
      const st = await res.json();
      updateCameraUI(st, false);
    } catch (_) {}
  }

  async function pushCameraConfig() {
    if (!camAutoMotionInput || !camHoldSelect) return;
    const val = camHoldSelect.value;
    const alwaysOn = val === "always";
    const holdSec = alwaysOn ? (cameraState ? cameraState.hold_seconds : 30) : Number(val) || 30;
    const yoloOn = camYoloToggle ? Boolean(camYoloToggle.checked) : true;
    const confVal = camConfSelect ? Number(camConfSelect.value) || 0.36 : 0.36;
    try {
      const res = await fetch("/api/camera/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          auto_motion_enabled: Boolean(camAutoMotionInput.checked),
          hold_seconds: holdSec,
          always_on: alwaysOn,
          yolo_enabled: yoloOn,
          person_conf_threshold: confVal,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.camera) updateCameraUI(data.camera, false);
      }
    } catch (_) {}
  }

  if (camAutoMotionInput) camAutoMotionInput.addEventListener("change", pushCameraConfig);
  if (camYoloToggle) camYoloToggle.addEventListener("change", pushCameraConfig);
  if (camConfSelect) camConfSelect.addEventListener("change", pushCameraConfig);
  if (camHoldSelect) camHoldSelect.addEventListener("change", pushCameraConfig);

  async function startCameraManually() {
    try {
      const res = await fetch("/api/camera/start", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        streamAttached = false;
        if (data.camera) updateCameraUI(data.camera, false);
      }
    } catch (_) {}
  }

  if (btnCamQuickStart) btnCamQuickStart.addEventListener("click", startCameraManually);

  if (btnCamToggle) {
    btnCamToggle.addEventListener("click", async () => {
      if (cameraState && cameraState.is_running) {
        try {
          const res = await fetch("/api/camera/stop", { method: "POST" });
          if (res.ok) {
            const data = await res.json();
            if (data.camera) updateCameraUI(data.camera, false);
          }
        } catch (_) {}
      } else {
        await startCameraManually();
      }
    });
  }

  if (btnCamSnapshot) {
    btnCamSnapshot.addEventListener("click", async () => {
      btnCamSnapshot.disabled = true;
      try {
        const res = await fetch("/api/camera/snapshot", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          if (data.camera) updateCameraUI(data.camera, false);
          showToast({
            title: "📸 카메라 스냅샷 저장 완료",
            message: `우측 스냅샷 목록에 새 이미지(${data.filename})가 추가되었습니다.`,
            severity: "warning",
            recorded_at: new Date().toISOString(),
          });
        }
      } catch (_) {
      } finally {
        btnCamSnapshot.disabled = false;
      }
    });
  }

  if (btnCamFullscreen && camViewport) {
    btnCamFullscreen.addEventListener("click", () => {
      if (!document.fullscreenElement) {
        camViewport.requestFullscreen?.().catch(() => {});
      } else {
        document.exitFullscreen?.().catch(() => {});
      }
    });
  }

  // Clicking the Motion sensor card scrolls smoothly to the live camera panel
  const cardMotionEl = document.getElementById("card-motion");
  if (cardMotionEl) {
    cardMotionEl.style.cursor = "pointer";
    cardMotionEl.addEventListener("click", () => {
      const sec = document.getElementById("camera-section");
      if (sec) sec.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
  // ==========================================================================
  // Jetson Orin Nano CUDA Tensor-Core LSTM Multi-Horizon Forecast & Popup UI
  // ==========================================================================
  let forecastData = null;
  let forecastConfig = {
    forecast_alerts_enabled: true,
    popup_enabled: true,
    horizon_minutes: 60,
    popup_cooldown_sec: 90,
    pred_temp_min: 18.0,
    pred_temp_max: 32.0,
    pred_humi_min: 20.0,
    pred_humi_max: 70.0,
    pred_power_min: 0.0,
    pred_power_max: 250.0,
  };
  let forecastBreaches = [];
  let activePopupBreaches = [];
  const snoozedForecastUntil = {}; // key: "metric:direction" -> epoch ms

  const lstmAccelBadge = document.getElementById("lstm-accel-badge");
  const lstmGpuStatTag = document.getElementById("lstm-gpu-stat-tag");
  const lstmTrainStatTag = document.getElementById("lstm-train-stat-tag");
  const forecastHorizonLabel = document.getElementById("forecast-horizon-label");
  const horizonTabBtns = document.querySelectorAll(".horizon-tab");
  const btnRetrainLstm = document.getElementById("btn-retrain-lstm");
  const selectForecastTest = document.getElementById("select-forecast-test");
  const btnRunForecastTest = document.getElementById("btn-run-forecast-test");

  const fcardTemp = document.getElementById("fcard-temperature");
  const fcardHumi = document.getElementById("fcard-humidity");
  const fcardPower = document.getElementById("fcard-power");
  const fbadgeTemp = document.getElementById("fbadge-temperature");
  const fbadgeHumi = document.getElementById("fbadge-humidity");
  const fbadgePower = document.getElementById("fbadge-power");

  const fvalTempNow = document.getElementById("fval-temp-now");
  const fvalTemp15m = document.getElementById("fval-temp-15m");
  const fvalTemp30m = document.getElementById("fval-temp-30m");
  const fvalTempEnd = document.getElementById("fval-temp-end");
  const flblTempEnd = document.getElementById("flbl-temp-end");
  const frangeTemp = document.getElementById("frange-temperature");
  const flimitTemp = document.getElementById("flimit-temperature");

  const fvalHumiNow = document.getElementById("fval-humi-now");
  const fvalHumi15m = document.getElementById("fval-humi-15m");
  const fvalHumi30m = document.getElementById("fval-humi-30m");
  const fvalHumiEnd = document.getElementById("fval-humi-end");
  const flblHumiEnd = document.getElementById("flbl-humi-end");
  const frangeHumi = document.getElementById("frange-humidity");
  const flimitHumi = document.getElementById("flimit-humidity");

  const fvalPowerNow = document.getElementById("fval-power-now");
  const fvalPower15m = document.getElementById("fval-power-15m");
  const fvalPower30m = document.getElementById("fval-power-30m");
  const fvalPowerEnd = document.getElementById("fval-power-end");
  const flblPowerEnd = document.getElementById("flbl-power-end");
  const frangePower = document.getElementById("frange-power");
  const flimitPower = document.getElementById("flimit-power");

  const forecastClimateCanvas = document.getElementById("chart-forecast-climate");
  const forecastPowerCanvas = document.getElementById("chart-forecast-power");

  // Predictive Center Popup Modal Elements
  const forecastPopupModal = document.getElementById("forecast-popup-modal");
  const forecastPopupTitle = document.getElementById("forecast-popup-title");
  const forecastPopupLead = document.getElementById("forecast-popup-lead");
  const forecastPopupList = document.getElementById("forecast-popup-list");
  const btnCloseForecastPopup = document.getElementById("btn-close-forecast-popup");
  const btnPopupSnooze = document.getElementById("btn-popup-snooze");
  const btnPopupOpenCfg = document.getElementById("btn-popup-open-cfg");
  const btnPopupGotoChart = document.getElementById("btn-popup-goto-chart");

  // Forecast Settings Modal Elements
  const forecastConfigModal = document.getElementById("forecast-config-modal");
  const btnForecastModal = document.getElementById("btn-forecast-modal");
  const btnOpenForecastCfgInline = document.getElementById("btn-open-forecast-cfg-inline");
  const btnCloseForecastCfg = document.getElementById("btn-close-forecast-cfg");
  const btnCancelForecastCfg = document.getElementById("btn-cancel-forecast-cfg");
  const formForecastConfig = document.getElementById("form-forecast-config");
  const fcfgSaveStatus = document.getElementById("fcfg-save-status");

  const fcfgAlertsEnabled = document.getElementById("fcfg-alerts-enabled");
  const fcfgPopupEnabled = document.getElementById("fcfg-popup-enabled");
  const fcfgHorizon = document.getElementById("fcfg-horizon");
  const fcfgCooldownSec = document.getElementById("fcfg-cooldown-sec");
  const fcfgTempMin = document.getElementById("fcfg-temp-min");
  const fcfgTempMax = document.getElementById("fcfg-temp-max");
  const fcfgHumiMin = document.getElementById("fcfg-humi-min");
  const fcfgHumiMax = document.getElementById("fcfg-humi-max");
  const fcfgPowerMin = document.getElementById("fcfg-power-min");
  const fcfgPowerMax = document.getElementById("fcfg-power-max");

  function playPredictivePopupChime() {
    if (!soundEnabled) return;
    try {
      const ctx = ensureAudioContext();
      if (!ctx) return;
      const now = ctx.currentTime;
      [523.25, 659.25, 987.77].forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, now + idx * 0.13);
        gain.gain.setValueAtTime(0.0001, now + idx * 0.13);
        gain.gain.exponentialRampToValueAtTime(0.16, now + idx * 0.13 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.13 + 0.15);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.13);
        osc.stop(now + idx * 0.13 + 0.16);
      });
    } catch (_) {}
  }

  function openForecastWarningPopup(breaches, isSimulation = false) {
    if (!forecastPopupModal || !Array.isArray(breaches) || !breaches.length) return;
    if (!isSimulation && forecastConfig && !forecastConfig.popup_enabled) return;

    const nowMs = Date.now();
    const filtered = isSimulation
      ? breaches
      : breaches.filter((b) => {
          const key = `${b.metric}:${b.direction}`;
          return !snoozedForecastUntil[key] || nowMs >= snoozedForecastUntil[key];
        });

    if (!filtered.length) return;
    activePopupBreaches = filtered;

    const horizonMin = (forecastData && forecastData.horizon_minutes) || forecastConfig.horizon_minutes || 60;
    if (forecastPopupTitle) {
      forecastPopupTitle.textContent = isSimulation
        ? `🔮 [시뮬레이션] 향후 ${horizonMin}분 내 예측 임계값 이탈 경보!`
        : `🔮 향후 ${horizonMin}분 내 센서 예측치 임계값 이탈 경보 (${filtered.length}건)`;
    }
    if (forecastPopupLead) {
      forecastPopupLead.textContent =
        "Jetson Orin Nano Attention-LSTM 모델이 현재 센서값과 과거 추이를 분석한 결과, 곧 아래 항목이 설정된 임계 범위를 벗어날 것으로 예측되었습니다.";
    }
    if (forecastPopupList) {
      forecastPopupList.innerHTML = filtered
        .map((b) => {
          const dirClass = b.direction === "low" ? "dir-low" : "dir-high";
          const dirBadge = b.direction === "low" ? "▼ 하한 미만 예상" : "▲ 상한 초과 예상";
          return `
            <div class="popup-breach-card ${dirClass}">
              <div class="popup-breach-title">${dirBadge} · ${escapeHtml(b.title)}</div>
              <div class="popup-breach-msg">${escapeHtml(b.message)}</div>
              <div class="popup-breach-meta">예상 돌파 시각: ${formatTime(b.breach_at)} (약 +${b.eta_minutes}분 후) · 기준치 ${b.threshold_value}${escapeHtml(b.unit)}</div>
            </div>
          `;
        })
        .join("");
    }

    forecastPopupModal.hidden = false;
    playPredictivePopupChime();
    filtered.forEach((b) => triggerBrowserNotification(b));
  }

  function closeForecastPopup() {
    if (forecastPopupModal) forecastPopupModal.hidden = true;
  }

  if (btnCloseForecastPopup) btnCloseForecastPopup.addEventListener("click", closeForecastPopup);
  if (forecastPopupModal) {
    forecastPopupModal.addEventListener("click", (e) => {
      if (e.target === forecastPopupModal) closeForecastPopup();
    });
  }
  if (btnPopupSnooze) {
    btnPopupSnooze.addEventListener("click", () => {
      const until = Date.now() + 10 * 60 * 1000;
      activePopupBreaches.forEach((b) => {
        snoozedForecastUntil[`${b.metric}:${b.direction}`] = until;
      });
      closeForecastPopup();
    });
  }
  if (btnPopupGotoChart) {
    btnPopupGotoChart.addEventListener("click", () => {
      closeForecastPopup();
      const sec = document.getElementById("forecast-section");
      if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
  if (btnPopupOpenCfg) {
    btnPopupOpenCfg.addEventListener("click", () => {
      closeForecastPopup();
      openForecastConfigModal();
    });
  }

  function populateForecastConfigForm(cfg) {
    if (!cfg) return;
    if (fcfgAlertsEnabled) fcfgAlertsEnabled.checked = Boolean(cfg.forecast_alerts_enabled);
    if (fcfgPopupEnabled) fcfgPopupEnabled.checked = Boolean(cfg.popup_enabled);
    if (fcfgHorizon) fcfgHorizon.value = String(cfg.horizon_minutes || 60);
    if (fcfgCooldownSec) fcfgCooldownSec.value = cfg.popup_cooldown_sec ?? 90;
    if (fcfgTempMin) fcfgTempMin.value = cfg.pred_temp_min ?? 18.0;
    if (fcfgTempMax) fcfgTempMax.value = cfg.pred_temp_max ?? 32.0;
    if (fcfgHumiMin) fcfgHumiMin.value = cfg.pred_humi_min ?? 20.0;
    if (fcfgHumiMax) fcfgHumiMax.value = cfg.pred_humi_max ?? 70.0;
    if (fcfgPowerMin) fcfgPowerMin.value = cfg.pred_power_min ?? 0.0;
    if (fcfgPowerMax) fcfgPowerMax.value = cfg.pred_power_max ?? 250.0;
  }

  function openForecastConfigModal() {
    if (!forecastConfigModal) return;
    populateForecastConfigForm(forecastConfig);
    if (fcfgSaveStatus) fcfgSaveStatus.textContent = "";
    forecastConfigModal.hidden = false;
  }

  function closeForecastConfigModal() {
    if (forecastConfigModal) forecastConfigModal.hidden = true;
  }

  if (btnForecastModal) btnForecastModal.addEventListener("click", openForecastConfigModal);
  if (btnOpenForecastCfgInline) {
    btnOpenForecastCfgInline.addEventListener("click", openForecastConfigModal);
  }
  if (btnCloseForecastCfg) btnCloseForecastCfg.addEventListener("click", closeForecastConfigModal);
  if (btnCancelForecastCfg) btnCancelForecastCfg.addEventListener("click", closeForecastConfigModal);
  if (forecastConfigModal) {
    forecastConfigModal.addEventListener("click", (e) => {
      if (e.target === forecastConfigModal) closeForecastConfigModal();
    });
  }

  if (formForecastConfig) {
    formForecastConfig.addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        forecast_alerts_enabled: Boolean(fcfgAlertsEnabled.checked),
        popup_enabled: Boolean(fcfgPopupEnabled.checked),
        horizon_minutes: Number(fcfgHorizon.value) || 60,
        popup_cooldown_sec: Number(fcfgCooldownSec.value) || 90,
        pred_temp_min: Number(fcfgTempMin.value),
        pred_temp_max: Number(fcfgTempMax.value),
        pred_humi_min: Number(fcfgHumiMin.value),
        pred_humi_max: Number(fcfgHumiMax.value),
        pred_power_min: Number(fcfgPowerMin.value),
        pred_power_max: Number(fcfgPowerMax.value),
      };
      try {
        const res = await fetch("/api/forecast/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw new Error("예측 설정 저장 실패");
        const data = await res.json();
        forecastConfig = data.config;
        if (data.forecast) forecastData = data.forecast;
        forecastBreaches = data.forecast_breaches || [];
        Object.keys(snoozedForecastUntil).forEach((k) => delete snoozedForecastUntil[k]);
        updateForecastUI();
        renderAllCharts();
        if (fcfgSaveStatus) fcfgSaveStatus.textContent = "✓ 예측 기준 저장 완료!";
        setTimeout(() => {
          closeForecastConfigModal();
          if (data.popup_breaches && data.popup_breaches.length > 0) {
            openForecastWarningPopup(data.popup_breaches, false);
          }
        }, 550);
      } catch (_) {
        if (fcfgSaveStatus) fcfgSaveStatus.textContent = "저장 중 오류가 발생했습니다.";
      }
    });
  }

  horizonTabBtns.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const h = Number(btn.dataset.horizon || 60);
      horizonTabBtns.forEach((b) => b.classList.toggle("active", b === btn));
      try {
        const res = await fetch(`/api/forecast?horizon=${h}`);
        if (!res.ok) return;
        const data = await res.json();
        if (data.forecast) forecastData = data.forecast;
        if (data.forecast_config) forecastConfig = { ...forecastConfig, ...data.forecast_config, horizon_minutes: h };
        forecastBreaches = data.forecast_breaches || [];
        updateForecastUI();
        renderAllCharts();
      } catch (_) {}
    });
  });

  if (btnRetrainLstm) {
    btnRetrainLstm.addEventListener("click", async () => {
      const origText = btnRetrainLstm.textContent;
      btnRetrainLstm.disabled = true;
      btnRetrainLstm.textContent = "⏳ Orin GPU 학습 중...";
      try {
        const res = await fetch("/api/forecast/retrain?epochs=28", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          if (data.forecast) forecastData = data.forecast;
          forecastBreaches = data.forecast_breaches || [];
          updateForecastUI();
          renderAllCharts();
          showToast({
            title: "Jetson Orin GPU LSTM 재학습 완료",
            message: `총 ${data.engine.trained_epochs} Epoch 누적 학습 완료 (추론 ${data.forecast.engine.last_infer_latency_ms}ms · 온도 MAE ±${data.engine.val_mae.temperature}°C)`,
            severity: "warning",
            recorded_at: new Date().toISOString(),
          });
        }
      } catch (_) {
      } finally {
        btnRetrainLstm.disabled = false;
        btnRetrainLstm.textContent = origText;
      }
    });
  }

  if (btnRunForecastTest && selectForecastTest) {
    btnRunForecastTest.addEventListener("click", async () => {
      ensureAudioContext();
      const scenario = selectForecastTest.value || "temp_high";
      btnRunForecastTest.disabled = true;
      try {
        await fetch("/api/forecast/test-popup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ scenario }),
        });
      } catch (e) {
        console.error("Forecast popup simulation failed:", e);
      } finally {
        setTimeout(() => {
          btnRunForecastTest.disabled = false;
        }, 500);
      }
    });
  }

  function updateForecastUI() {
    if (!forecastData) return;
    const hMin = forecastData.horizon_minutes || forecastConfig.horizon_minutes || 60;
    if (forecastHorizonLabel) {
      forecastHorizonLabel.textContent = hMin === 60 ? "향후 1시간(60분)" : `향후 ${hMin}분`;
    }
    horizonTabBtns.forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.horizon) === Number(hMin));
    });

    const eng = forecastData.engine || {};
    if (lstmAccelBadge) {
      lstmAccelBadge.textContent = eng.use_cuda
        ? `CUDA ${eng.cuda_version || "13.2"} · TENSOR CORE FP16`
        : "ARM64 CPU ENGINE";
    }
    if (lstmGpuStatTag) {
      const gpuLoad =
        eng.gpu_load_pct !== null && eng.gpu_load_pct !== undefined
          ? `Orin GPU ${Number(eng.gpu_load_pct).toFixed(0)}%`
          : eng.gpu_name || "Orin GPU";
      lstmGpuStatTag.textContent = `${gpuLoad} · 추론 ${eng.last_infer_latency_ms ?? "--"}ms (${eng.mc_dropout_paths || 32}경로 병렬)`;
    }
    if (lstmTrainStatTag) {
      if (eng.is_training) {
        lstmTrainStatTag.textContent = "⚡ GPU 백그라운드 학습 진행 중...";
      } else {
        const maeT = eng.val_mae ? `±${eng.val_mae.temperature}°C` : "";
        lstmTrainStatTag.textContent = `누적 ${eng.trained_epochs || 0} Epoch 학습됨 ${maeT}`;
      }
    }

    const sum = forecastData.summary || {};
    const breachByMetric = {};
    (forecastBreaches || []).forEach((b) => {
      breachByMetric[b.metric] = b;
    });

    function fillCard(
      metricKey,
      unit,
      cardEl,
      badgeEl,
      nowEl,
      m15El,
      m30El,
      endEl,
      endLblEl,
      rangeEl,
      limitEl,
      limitStr
    ) {
      const s = sum[metricKey];
      if (!s) return;
      const dec = unit === "W" ? 1 : 1;
      if (nowEl) nowEl.textContent = `${Number(s.current).toFixed(dec)}${unit}`;
      if (m15El) m15El.textContent = `${Number(s.m15).toFixed(dec)}${unit}`;
      if (m30El) m30El.textContent = `${Number(s.m30).toFixed(dec)}${unit}`;
      if (endEl) endEl.textContent = `${Number(s.end).toFixed(dec)}${unit}`;
      if (endLblEl) endLblEl.textContent = `+${hMin}분`;
      if (rangeEl) {
        rangeEl.textContent = `예상 범위: ${Number(s.min).toFixed(dec)} ~ ${Number(s.max).toFixed(dec)}${unit}`;
      }
      if (limitEl) limitEl.textContent = limitStr;

      if (!cardEl || !badgeEl) return;
      cardEl.classList.remove("fbreach-high", "fbreach-low");
      badgeEl.classList.remove("trend-up", "trend-down", "breach-warn");

      const br = breachByMetric[metricKey];
      if (br) {
        cardEl.classList.add(br.direction === "high" ? "fbreach-high" : "fbreach-low");
        badgeEl.classList.add("breach-warn");
        badgeEl.textContent =
          br.direction === "high"
            ? `⚠️ +${br.eta_minutes}분 후 상한 초과 예상`
            : `⚠️ +${br.eta_minutes}분 후 하한 미만 예상`;
      } else if (s.trend === "rising") {
        badgeEl.classList.add("trend-up");
        badgeEl.textContent = `↗ 상승 추세 (${s.delta_end >= 0 ? "+" : ""}${Number(s.delta_end).toFixed(1)}${unit})`;
      } else if (s.trend === "falling") {
        badgeEl.classList.add("trend-down");
        badgeEl.textContent = `↘ 하강 추세 (${Number(s.delta_end).toFixed(1)}${unit})`;
      } else {
        badgeEl.textContent = "→ 안정 유지 예상";
      }
    }

    fillCard(
      "temperature",
      "°C",
      fcardTemp,
      fbadgeTemp,
      fvalTempNow,
      fvalTemp15m,
      fvalTemp30m,
      fvalTempEnd,
      flblTempEnd,
      frangeTemp,
      flimitTemp,
      `팝업 기준: ${forecastConfig.pred_temp_min}~${forecastConfig.pred_temp_max}°C`
    );
    fillCard(
      "humidity",
      "%",
      fcardHumi,
      fbadgeHumi,
      fvalHumiNow,
      fvalHumi15m,
      fvalHumi30m,
      fvalHumiEnd,
      flblHumiEnd,
      frangeHumi,
      flimitHumi,
      `팝업 기준: ${forecastConfig.pred_humi_min}~${forecastConfig.pred_humi_max}%`
    );
    fillCard(
      "power",
      "W",
      fcardPower,
      fbadgePower,
      fvalPowerNow,
      fvalPower15m,
      fvalPower30m,
      fvalPowerEnd,
      flblPowerEnd,
      frangePower,
      flimitPower,
      forecastConfig.pred_power_min > 0
        ? `팝업 기준: ${forecastConfig.pred_power_min}~${forecastConfig.pred_power_max}W`
        : `팝업 상한: ${forecastConfig.pred_power_max}W`
    );
  }

  function drawForecastClimateChart() {
    if (!forecastClimateCanvas) return;
    const { ctx, width, height } = setupHiDPICanvas(forecastClimateCanvas);
    ctx.clearRect(0, 0, width, height);

    if (!forecastData || !Array.isArray(forecastData.forecast_series) || !forecastData.forecast_series.length) {
      ctx.fillStyle = "hsl(215, 12%, 58%)";
      ctx.font = "13px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Jetson Orin GPU에서 LSTM 예측 시계열을 준비 중입니다...", width / 2, height / 2);
      return;
    }

    const past = forecastData.past_series || [];
    const fut = forecastData.forecast_series;
    const curr = forecastData.current || { temperature: 22, humidity: 30 };

    const padLeft = 42;
    const padRight = 42;
    const padTop = 18;
    const padBottom = 28;
    const plotW = Math.max(20, width - padLeft - padRight);
    const plotH = Math.max(20, height - padTop - padBottom);

    const allTemps = [
      ...past.map((p) => Number(p.temperature)),
      Number(curr.temperature),
      ...fut.map((p) => Number(p.temp_low)),
      ...fut.map((p) => Number(p.temp_high)),
      Number(forecastConfig.pred_temp_max),
    ];
    const allHumis = [
      ...past.map((p) => Number(p.humidity)),
      Number(curr.humidity),
      ...fut.map((p) => Number(p.humi_low)),
      ...fut.map((p) => Number(p.humi_high)),
    ];

    const minTemp = Math.floor(Math.min(...allTemps, 16) - 2);
    const maxTemp = Math.ceil(Math.max(...allTemps, 33) + 2);
    const minHumi = Math.max(0, Math.floor(Math.min(...allHumis, 20) - 5));
    const maxHumi = Math.min(100, Math.ceil(Math.max(...allHumis, 70) + 5));

    // Grid lines
    ctx.strokeStyle = "hsl(214, 18%, 91%)";
    ctx.lineWidth = 1;
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const y = padTop + (plotH / steps) * i;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();

      const tVal = maxTemp - ((maxTemp - minTemp) / steps) * i;
      ctx.fillStyle = "hsl(14, 72%, 44%)";
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${tVal.toFixed(0)}°`, padLeft - 6, y + 4);

      const hVal = maxHumi - ((maxHumi - minHumi) / steps) * i;
      ctx.fillStyle = "hsl(204, 76%, 40%)";
      ctx.textAlign = "left";
      ctx.fillText(`${hVal.toFixed(0)}%`, padLeft + plotW + 6, y + 4);
    }

    const pastCount = Math.max(1, past.length);
    const futCount = fut.length;
    const totalSlots = pastCount + futCount;
    const nowSlot = pastCount - 1;

    const getSlotX = (slot) => padLeft + (slot / Math.max(1, totalSlots - 1)) * plotW;
    const getTempY = (v) => padTop + plotH - ((v - minTemp) / Math.max(1, maxTemp - minTemp)) * plotH;
    const getHumiY = (v) => padTop + plotH - ((v - minHumi) / Math.max(1, maxHumi - minHumi)) * plotH;

    const nowX = getSlotX(nowSlot);

    // Subtle shaded future region background
    ctx.fillStyle = "hsla(256, 85%, 60%, 0.04)";
    ctx.fillRect(nowX, padTop, padLeft + plotW - nowX, plotH);

    // Draw temperature upper predictive threshold dashed line
    const thMaxY = getTempY(Number(forecastConfig.pred_temp_max));
    if (thMaxY >= padTop && thMaxY <= padTop + plotH) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "hsla(0, 80%, 50%, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(nowX, thMaxY);
      ctx.lineTo(padLeft + plotW, thMaxY);
      ctx.stroke();
      ctx.restore();
    }

    // Temperature P10~P90 confidence cone
    ctx.fillStyle = "hsla(14, 86%, 54%, 0.14)";
    ctx.beginPath();
    ctx.moveTo(nowX, getTempY(Number(curr.temperature)));
    fut.forEach((pt, i) => {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getTempY(Number(pt.temp_high)));
    });
    for (let i = fut.length - 1; i >= 0; i--) {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getTempY(Number(fut[i].temp_low)));
    }
    ctx.closePath();
    ctx.fill();

    // Humidity P10~P90 confidence cone
    ctx.fillStyle = "hsla(204, 86%, 48%, 0.12)";
    ctx.beginPath();
    ctx.moveTo(nowX, getHumiY(Number(curr.humidity)));
    fut.forEach((pt, i) => {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getHumiY(Number(pt.humi_high)));
    });
    for (let i = fut.length - 1; i >= 0; i--) {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getHumiY(Number(fut[i].humi_low)));
    }
    ctx.closePath();
    ctx.fill();

    // Past solid curves
    if (past.length > 0) {
      ctx.strokeStyle = "hsl(204, 86%, 44%)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      past.forEach((p, idx) => {
        const x = getSlotX(idx);
        const y = getHumiY(Number(p.humidity));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      ctx.strokeStyle = "hsl(14, 82%, 52%)";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      past.forEach((p, idx) => {
        const x = getSlotX(idx);
        const y = getTempY(Number(p.temperature));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Future dashed LSTM forecast curves
    ctx.save();
    ctx.setLineDash([6, 4]);

    ctx.strokeStyle = "hsl(204, 86%, 42%)";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(nowX, getHumiY(Number(curr.humidity)));
    fut.forEach((pt, i) => {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getHumiY(Number(pt.humidity)));
    });
    ctx.stroke();

    ctx.strokeStyle = "hsl(14, 86%, 50%)";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(nowX, getTempY(Number(curr.temperature)));
    fut.forEach((pt, i) => {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getTempY(Number(pt.temperature)));
    });
    ctx.stroke();
    ctx.restore();

    // Vertical NOW divider
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "hsl(256, 65%, 52%)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(nowX, padTop);
    ctx.lineTo(nowX, padTop + plotH);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "hsl(256, 65%, 46%)";
    ctx.font = "700 10px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.fillText("현재(NOW)", nowX, padTop - 5);

    // Highlight first breach point if any
    (forecastBreaches || []).forEach((b) => {
      if (b.metric === "temperature" || b.metric === "humidity") {
        const idx = Math.min(fut.length - 1, Math.max(0, b.eta_minutes - 1));
        const bx = getSlotX(nowSlot + 1 + idx);
        const by =
          b.metric === "temperature"
            ? getTempY(Number(fut[idx].temperature))
            : getHumiY(Number(fut[idx].humidity));
        ctx.fillStyle = b.direction === "high" ? "hsl(0, 84%, 50%)" : "hsl(204, 90%, 42%)";
        ctx.beginPath();
        ctx.arc(bx, by, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    // X-axis labels
    ctx.fillStyle = "hsl(215, 12%, 52%)";
    ctx.font = "10.5px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    const midFutIdx = Math.floor(futCount / 2);
    ctx.fillText(`+${fut[midFutIdx].minute_ahead}분`, getSlotX(nowSlot + 1 + midFutIdx), height - 8);
    ctx.fillText(`+${fut[futCount - 1].minute_ahead}분`, getSlotX(totalSlots - 1), height - 8);
    if (past.length > 2) {
      ctx.fillText("과거", getSlotX(0), height - 8);
    }
  }

  function drawForecastPowerChart() {
    if (!forecastPowerCanvas) return;
    const { ctx, width, height } = setupHiDPICanvas(forecastPowerCanvas);
    ctx.clearRect(0, 0, width, height);

    if (!forecastData || !Array.isArray(forecastData.forecast_series) || !forecastData.forecast_series.length) {
      ctx.fillStyle = "hsl(215, 12%, 58%)";
      ctx.font = "13px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Jetson Orin GPU에서 전력 예측 시계열을 준비 중입니다...", width / 2, height / 2);
      return;
    }

    const past = forecastData.past_series || [];
    const fut = forecastData.forecast_series;
    const curr = forecastData.current || { power: 0 };

    const padLeft = 46;
    const padRight = 20;
    const padTop = 18;
    const padBottom = 28;
    const plotW = Math.max(20, width - padLeft - padRight);
    const plotH = Math.max(20, height - padTop - padBottom);

    const allPowers = [
      ...past.map((p) => Number(p.power)),
      Number(curr.power),
      ...fut.map((p) => Number(p.power_high)),
      Number(forecastConfig.pred_power_max || 250),
    ];
    const maxPower = Math.max(300, Math.ceil(Math.max(...allPowers) * 1.15));

    ctx.strokeStyle = "hsl(214, 18%, 91%)";
    ctx.lineWidth = 1;
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const y = padTop + (plotH / steps) * i;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();

      const pVal = maxPower - (maxPower / steps) * i;
      ctx.fillStyle = "hsl(215, 15%, 42%)";
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${pVal.toFixed(0)}W`, padLeft - 6, y + 4);
    }

    const pastCount = Math.max(1, past.length);
    const futCount = fut.length;
    const totalSlots = pastCount + futCount;
    const nowSlot = pastCount - 1;
    const getSlotX = (slot) => padLeft + (slot / Math.max(1, totalSlots - 1)) * plotW;
    const getPowerY = (v) => padTop + plotH - (v / Math.max(1, maxPower)) * plotH;
    const nowX = getSlotX(nowSlot);

    ctx.fillStyle = "hsla(256, 85%, 60%, 0.04)";
    ctx.fillRect(nowX, padTop, padLeft + plotW - nowX, plotH);

    // Predictive upper power threshold dashed line
    const pMaxY = getPowerY(Number(forecastConfig.pred_power_max));
    if (pMaxY >= padTop && pMaxY <= padTop + plotH) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "hsla(0, 80%, 50%, 0.55)";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(padLeft, pMaxY);
      ctx.lineTo(padLeft + plotW, pMaxY);
      ctx.stroke();
      ctx.restore();
    }

    // Power P10~P90 confidence cone
    ctx.fillStyle = "hsla(262, 76%, 56%, 0.14)";
    ctx.beginPath();
    ctx.moveTo(nowX, getPowerY(Number(curr.power)));
    fut.forEach((pt, i) => {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getPowerY(Number(pt.power_high)));
    });
    for (let i = fut.length - 1; i >= 0; i--) {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getPowerY(Number(fut[i].power_low)));
    }
    ctx.closePath();
    ctx.fill();

    // Past solid curve
    if (past.length > 0) {
      ctx.strokeStyle = "hsl(36, 90%, 46%)";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      past.forEach((p, idx) => {
        const x = getSlotX(idx);
        const y = getPowerY(Number(p.power));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Future dashed LSTM curve
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "hsl(262, 76%, 52%)";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(nowX, getPowerY(Number(curr.power)));
    fut.forEach((pt, i) => {
      ctx.lineTo(getSlotX(nowSlot + 1 + i), getPowerY(Number(pt.power)));
    });
    ctx.stroke();
    ctx.restore();

    // NOW divider
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "hsl(256, 65%, 52%)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(nowX, padTop);
    ctx.lineTo(nowX, padTop + plotH);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "hsl(256, 65%, 46%)";
    ctx.font = "700 10px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.fillText("현재(NOW)", nowX, padTop - 5);

    (forecastBreaches || []).forEach((b) => {
      if (b.metric === "power") {
        const idx = Math.min(fut.length - 1, Math.max(0, b.eta_minutes - 1));
        const bx = getSlotX(nowSlot + 1 + idx);
        const by = getPowerY(Number(fut[idx].power));
        ctx.fillStyle = "hsl(0, 84%, 50%)";
        ctx.beginPath();
        ctx.arc(bx, by, 5.2, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    ctx.fillStyle = "hsl(215, 12%, 52%)";
    ctx.font = "10.5px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    const midFutIdx = Math.floor(futCount / 2);
    ctx.fillText(`+${fut[midFutIdx].minute_ahead}분`, getSlotX(nowSlot + 1 + midFutIdx), height - 8);
    ctx.fillText(`+${fut[futCount - 1].minute_ahead}분`, getSlotX(totalSlots - 1), height - 8);
    if (past.length > 2) {
      ctx.fillText("과거", getSlotX(0), height - 8);
    }
  }

  function renderAllCharts() {
    drawClimateChart();
    drawPowerChart();
    drawForecastClimateChart();
    drawForecastPowerChart();
  }

  async function fetchInitialHistory() {
    try {
      const [histRes, fRes, camRes] = await Promise.all([
        fetch(`/api/sensors/history?limit=${MAX_POINTS}`),
        fetch("/api/forecast"),
        fetch("/api/camera/status"),
      ]);
      if (histRes.ok) {
        const data = await histRes.json();
        if (Array.isArray(data.history)) {
          historyData = data.history.slice(-MAX_POINTS);
        }
        if (data.alert_config) alertConfig = data.alert_config;
        if (data.baseline) baselineInfo = data.baseline;
        if (Array.isArray(data.active_anomalies)) activeAnomalies = data.active_anomalies;
        if (Array.isArray(data.alert_history)) {
          alertHistory = data.alert_history;
          alertHistory.forEach((item) => {
            if (item.id) seenAlertIds.add(item.id);
          });
        }
        if (data.latest) updateLatestCard(data.latest);
        if (data.stats) updateStats(data.stats);
        if (data.jetson) updateJetsonStatus(data.jetson);
      }
      if (fRes.ok) {
        const fBundle = await fRes.json();
        if (fBundle.forecast) forecastData = fBundle.forecast;
        if (fBundle.forecast_config) forecastConfig = fBundle.forecast_config;
        if (Array.isArray(fBundle.forecast_breaches)) forecastBreaches = fBundle.forecast_breaches;
        updateForecastUI();
      }
      if (camRes && camRes.ok) {
        const camSt = await camRes.json();
        updateCameraUI(camSt, false);
      }

      updateBaselineAndAnomalyUI();
      renderAlertHistory();
      renderSerialConsole();
      renderAllCharts();
    } catch (err) {
      console.error("Initial history fetch error:", err);
    }
  }

  async function pollJetsonStatus() {
    try {
      const res = await fetch("/api/jetson/status");
      if (!res.ok) return;
      const info = await res.json();
      updateJetsonStatus(info);
    } catch (_) {}
  }

  function setConnectionStatus(online, label) {
    wsDot.classList.toggle("online", online);
    wsText.textContent = label;
  }

  function connectWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      setConnectionStatus(true, "실시간 수신 중 (WebSocket)");
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (wsPingTimer) clearInterval(wsPingTimer);
      wsPingTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send("ping");
        }
      }, 25000);
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "snapshot") {
          if (Array.isArray(msg.history)) {
            historyData = msg.history.slice(-MAX_POINTS);
          }
          if (msg.alert_config) alertConfig = msg.alert_config;
          if (msg.baseline) baselineInfo = msg.baseline;
          if (Array.isArray(msg.active_anomalies)) activeAnomalies = msg.active_anomalies;
          if (Array.isArray(msg.alert_history)) {
            alertHistory = msg.alert_history;
            alertHistory.forEach((item) => {
              if (item.id) seenAlertIds.add(item.id);
            });
          }
          if (msg.latest) updateLatestCard(msg.latest);
          if (msg.stats) updateStats(msg.stats);
          if (msg.jetson) updateJetsonStatus(msg.jetson);
          if (msg.forecast) forecastData = msg.forecast;
          if (msg.forecast_config) forecastConfig = msg.forecast_config;
          if (Array.isArray(msg.forecast_breaches)) forecastBreaches = msg.forecast_breaches;
          if (msg.camera) updateCameraUI(msg.camera, false);

          updateBaselineAndAnomalyUI();
          updateForecastUI();
          if (Array.isArray(msg.popup_breaches) && msg.popup_breaches.length > 0) {
            openForecastWarningPopup(msg.popup_breaches, false);
          }
          renderAlertHistory();
          renderSerialConsole();
          renderAllCharts();
        } else if (msg.type === "sensor_reading" && msg.reading) {
          historyData.push(msg.reading);
          if (historyData.length > MAX_POINTS) {
            historyData = historyData.slice(-MAX_POINTS);
          }
          if (msg.alert_config) alertConfig = msg.alert_config;
          if (msg.baseline) baselineInfo = msg.baseline;
          if (Array.isArray(msg.active_anomalies)) activeAnomalies = msg.active_anomalies;
          if (msg.forecast) forecastData = msg.forecast;
          if (msg.forecast_config) forecastConfig = msg.forecast_config;
          if (Array.isArray(msg.forecast_breaches)) forecastBreaches = msg.forecast_breaches;

          updateLatestCard(msg.reading);
          if (msg.stats) updateStats(msg.stats);
          if (msg.jetson) updateJetsonStatus(msg.jetson);
          if (msg.camera) {
            updateCameraUI(msg.camera, Boolean(msg.camera_just_activated));
          }

          updateBaselineAndAnomalyUI();
          updateForecastUI();
          if (Array.isArray(msg.new_alerts) && msg.new_alerts.length > 0) {
            handleIncomingNewAlerts(msg.new_alerts);
          }
          if (Array.isArray(msg.popup_breaches) && msg.popup_breaches.length > 0) {
            openForecastWarningPopup(msg.popup_breaches, false);
          }
          renderSerialConsole();
          renderAllCharts();
        } else if (msg.type === "camera_updated") {
          if (msg.camera) updateCameraUI(msg.camera, false);
          if (msg.face_event) handleFaceEvent(msg.face_event);
        } else if (msg.type === "forecast_updated") {
          if (msg.forecast) forecastData = msg.forecast;
          if (msg.forecast_config) forecastConfig = msg.forecast_config;
          if (Array.isArray(msg.forecast_breaches)) forecastBreaches = msg.forecast_breaches;
          updateForecastUI();
          renderAllCharts();
          if (Array.isArray(msg.popup_breaches) && msg.popup_breaches.length > 0) {
            openForecastWarningPopup(msg.popup_breaches, Boolean(msg.is_simulation));
          }
        } else if (msg.type === "alert_config_updated") {
          if (msg.alert_config) alertConfig = msg.alert_config;
          if (msg.baseline) baselineInfo = msg.baseline;
          if (Array.isArray(msg.active_anomalies)) activeAnomalies = msg.active_anomalies;
          updateBaselineAndAnomalyUI();
          renderAllCharts();
        } else if (msg.type === "alerts_cleared") {
          alertHistory = [];
          seenAlertIds.clear();
          renderAlertHistory();
        } else if (msg.type === "pong") {
          if (msg.jetson) updateJetsonStatus(msg.jetson);
          if (msg.camera) updateCameraUI(msg.camera, false);
        } else if (msg.type === "cleared") {
          historyData = [];
          activeAnomalies = [];
          updateBaselineAndAnomalyUI();
          renderSerialConsole();
          renderAllCharts();
        }
      } catch (e) {
        console.error("WS message parse error:", e);
      }
    };

    ws.onclose = () => {
      if (wsPingTimer) {
        clearInterval(wsPingTimer);
        wsPingTimer = null;
      }
      setConnectionStatus(false, "재연결 대기 중...");
      reconnectTimer = setTimeout(connectWebSocket, 2500);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  // Manual normal sample packet button (near current baseline so normal tests stay normal)
  if (btnSendSample) {
    btnSendSample.addEventListener("click", async () => {
      const baseT =
        baselineInfo && baselineInfo.temperature !== null ? Number(baselineInfo.temperature) : 25.0;
      const baseH =
        baselineInfo && baselineInfo.humidity !== null ? Number(baselineInfo.humidity) : 42.0;
      const baseP =
        baselineInfo && baselineInfo.power !== null ? Number(baselineInfo.power) : 45.0;

      const temp = +(baseT + (Math.random() * 1.2 - 0.6)).toFixed(2);
      const humi = Math.min(99, Math.max(5, +(baseH + (Math.random() * 3.0 - 1.5)).toFixed(2)));
      const motion = Math.random() < 0.35 ? 1 : 0;
      const power = Math.max(0, +(baseP + (Math.random() * 18.0 - 9.0)).toFixed(2));
      const current = +(power / 220.0).toFixed(2);
      const raw = `${temp.toFixed(2)},${humi.toFixed(2)},${motion},${current.toFixed(2)},${power.toFixed(2)}`;

      try {
        await fetch("/api/sensors", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            temperature: temp,
            humidity: humi,
            motion: motion,
            current: current,
            power: power,
            raw: raw,
            device_id: "jetson-orin-nano-01",
            source: "manual-test",
          }),
        });
      } catch (e) {
        console.error("Failed to send test packet:", e);
      }
    });
  }

  window.addEventListener("resize", () => {
    renderAllCharts();
  });

  fetchInitialHistory();
  connectWebSocket();
  setInterval(pollJetsonStatus, 15000);
})();
