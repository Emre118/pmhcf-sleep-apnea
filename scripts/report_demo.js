/* Offline replay only. All displayed predictions come from the frozen experiment. */
(() => {
  "use strict";
  const data = JSON.parse(document.getElementById("replay-data").textContent);
  const byId = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const state = {record: 0, index: 15, feature: 2, stage: 1};
  const names = {1: "standart", 2: "kisisel", 3: "sonuclar"};
  let timer = null;
  const fmt = (value, digits = 1) => value === null ? "Ölçülemedi" : Number(value).toLocaleString("tr-TR", {minimumFractionDigits: digits, maximumFractionDigits: digits});
  const signed = value => (value > 0 ? "+" : "") + fmt(value, 2);
  const label = value => value ? "Apne" : "Apne yok";
  const record = () => data.records[state.record];
  const point = () => record().points[state.index];
  const feature = () => data.features[state.feature];
  const measure = value => value === null ? "Ölçülemedi" : fmt(value * feature().factor) + " " + feature().unit;
  const period = minute => minute + ":00–" + (minute + 1) + ":00";
  const past = (minutes) => record().points.filter(p => p.minute >= point().minute - minutes && p.minute < point().minute);
  const text = (id, value) => { byId(id).textContent = value; };

  function stop() {
    if (timer !== null) clearInterval(timer);
    timer = null;
    text("play-button", "▶ Oynat");
    byId("play-button").setAttribute("aria-pressed", "false");
  }

  function showStage(stage, focus = false) {
    stop();
    state.stage = stage;
    all(".page-panel").forEach(panel => { panel.hidden = panel.id !== "stage-" + stage; });
    all("[data-stage]").forEach(tab => {
      const selected = Number(tab.dataset.stage) === stage;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    byId("replay-controls").hidden = stage === 3;
    try { history.replaceState(null, "", "#" + names[stage]); } catch (_) { /* File URL navigation can be restricted. */ }
    if (focus) {
      byId("tab-" + stage).focus({preventScroll: true});
      document.querySelector(".tabs").scrollIntoView({block: "start"});
    }
  }

  function ecgChart(p) {
    const w = 960, left = 28, right = 932, mid = 75;
    // Constant scale across minutes; the stored normalized signal is clipped to ±10.
    let svg = "";
    for (let sec = 0; sec <= 6; sec++) {
      const x = left + (right-left) * sec / 6;
      svg += `<line x1="${x}" y1="8" x2="${x}" y2="136" stroke="#dce6ee"/><text x="${x}" y="156" text-anchor="middle" font-size="12" fill="#536779">${sec} sn</text>`;
    }
    [35, 75, 115].forEach(y => { svg += `<line x1="${left}" y1="${y}" x2="${right}" y2="${y}" stroke="#e0e8ef"/>`; });
    let path = "";
    p.ecg.forEach((v, i) => { if (v !== null) path += (path ? " L" : "M") + (left+(right-left)*i/(data.fs*data.ecg_seconds)).toFixed(2) + "," + (mid-v*6).toFixed(2); });
    svg += `<path d="${path}" fill="none" stroke="#3b6e99" stroke-width="1.6" stroke-linejoin="round"/>`;
    byId("ecg-chart").innerHTML = svg;
    text("ecg-record", record().id + " · " + (p.minute+1) + ". dakika");
  }

  function historyChart(p) {
    const f = state.feature, factor = feature().factor;
    const historyPoints = past(15);
    const shown = [...historyPoints, p];
    let values = shown.map(q => q.hrv[f]).filter(v => v !== null).map(v => v*factor);
    p.reference.forEach((r, j) => { if (p.available[j] && r[f] !== null) values.push(r[f]*factor); });
    if (!values.length) values = [0, 1];
    const low = Math.min(...values), high = Math.max(...values);
    const padding = Math.max((high-low)*.16, Math.abs(high)*.025, .5);
    const min = Math.max(0, low-padding), max = high+padding;
    const left = 65, right = 914, top = 28, bottom = 197;
    const x = minute => left+(right-left)*(minute-(p.minute-15))/15;
    const y = value => bottom-(value*factor-min)/(max-min)*(bottom-top);
    let svg = `<rect x="${x(p.minute-5)}" y="${top}" width="${x(p.minute)-x(p.minute-5)}" height="${bottom-top}" fill="#f0f8f5"/><text x="${left}" y="17" font-size="12" fill="#536779">${feature().name} (${feature().unit})</text>`;
    for (let i = 0; i <= 3; i++) {
      const yy = bottom-i*(bottom-top)/3, value = min+i*(max-min)/3;
      svg += `<line x1="${left}" y1="${yy}" x2="${right}" y2="${yy}" stroke="#e0e7ed"/><text x="${left-10}" y="${yy+4}" text-anchor="end" font-size="12" fill="#536779">${fmt(value)}</text>`;
    }
    [[15,"15 dk önce"],[10,"10 dk önce"],[5,"5 dk önce"],[0,"Mevcut"]].forEach(([d,t]) => {
      svg += `<text x="${x(p.minute-d)}" y="230" text-anchor="middle" font-size="12" fill="#536779">${t}</text>`;
    });
    [[1,15,"#526f8c"],[0,5,"#076e68"]].forEach(([j,k,color]) => {
      if (p.available[j] && p.reference[j][f] !== null) {
        const yy = y(p.reference[j][f]);
        svg += `<line data-reference-window="${k}" x1="${x(p.minute-k)}" x2="${x(p.minute-.3)}" y1="${yy}" y2="${yy}" stroke="${color}" stroke-width="2" stroke-dasharray="7 5"/>`;
      }
    });
    let previous = null;
    shown.forEach(q => {
      if (q.hrv[f] === null) { previous = null; return; }
      const xx = x(q.minute), yy = y(q.hrv[f]), current = q.minute === p.minute;
      if (previous !== null && q.minute-previous.minute === 1) {
        svg += `<line x1="${x(previous.minute)}" y1="${y(previous.hrv[f])}" x2="${xx}" y2="${yy}" stroke="#a8bac7" stroke-width="1.8"/>`;
      }
      svg += `<circle data-minute="${q.minute}" cx="${xx}" cy="${yy}" r="${current ? 6 : 4}" fill="${current ? "#ad6414" : "#627f96"}" stroke="white" stroke-width="1.5"><title>${q.minute+1}. dakika: ${measure(q.hrv[f])}</title></circle>`;
      previous = q;
    });
    if (!historyPoints.some(q => q.hrv[f] !== null)) {
      svg += `<text x="430" y="112" text-anchor="middle" font-size="15" fill="#536779">Henüz kullanılabilir geçmiş ölçüm yok.</text>`;
    }
    byId("history-chart").innerHTML = svg;
    text("feature-explanation", feature().explanation);
    text("current-value", measure(p.hrv[f]));
    text("current-period", (p.minute+1) + ". dakika · " + period(p.minute));
    [5,15].forEach((k,j) => {
      text("reference-"+k, p.available[j] ? measure(p.reference[j][f]) : "Yetersiz geçmiş");
      const count = past(k).filter(q => q.hrv.every(v => v !== null)).length;
      text("count-"+k, count + " geçerli geçmiş dakika · en az " + Math.ceil(k*.6) + " gerekir");
      text("change-"+k, k + " dk: " + (p.mask[j] ? signed(p.change[j][f]) : "devre dışı"));
    });
    const formulas = [5,15].map((k,j) => {
      if (!p.mask[j]) return k + " dk: geçmiş veya mevcut HRV yetersiz, değişim devre dışı.";
      const denominator = Math.max(p.mad[j][f], data.floor[f]);
      return k+" dk: ("+fmt(p.hrv[f]*factor,2)+" − "+fmt(p.reference[j][f]*factor,2)+") / "+fmt(denominator*factor,2)+" → "+signed(p.change[j][f])+" (±8 sınırı sonrası).";
    });
    text("formula-detail", feature().name + " için bu dakika: " + formulas.join(" "));
  }

  function scoreCards(p) {
    all("[data-score]").forEach(card => {
      const kind = card.dataset.score, [probability, prediction] = p[kind];
      const threshold = data.thresholds[kind], correct = prediction === p.label;
      card.innerHTML = `<div class="prediction-name">${kind === "old" ? "Standart CNN–HRV" : "Yeni sistem · PMHCF"}</div><div class="prediction-score"><strong title="${probability}">${fmt(probability,4)}</strong><span>apne skoru / 1</span></div><div class="track" aria-hidden="true"><div class="fill" style="width:${probability*100}%"></div><span class="threshold" style="left:${threshold*100}%"></span></div><div class="threshold-text" title="${threshold}">Karar eşiği: ${fmt(threshold,4)} · çizgi</div><div class="decision">Tahmin: ${label(prediction)}</div><div class="correctness ${correct ? "correct" : ""}">${correct ? "✓ Etiketle uyumlu" : "× Bu dakikada yanlış tahmin"}</div>`;
    });
    all("[data-truth]").forEach(node => { node.textContent = label(p.label); });
    const a = p.old[1] === p.label, b = p.new[1] === p.label;
    const outcome = a && b ? "Bu dakikada iki sistem de doğru tahmin etti." : !a && !b ? "Bu dakikada iki sistem de yanlış tahmin etti." : b ? "Bu dakikada kişisel düzeltme, standart sistemin yanlış tahminini düzeltti." : "Bu dakikada standart sistem doğruydu; kişisel düzeltme sonrası tahmin yanlış oldu.";
    byId("minute-outcome").innerHTML = `<strong>Veri setindeki gerçek etiket: ${label(p.label)}</strong>${outcome}`;
    text("base-inline", fmt(p.old[0],4));
    text("new-inline", fmt(p.new[0],4));
    const d = p.new[0]-p.old[0];
    text("score-direction", Math.abs(d) < .00005 ? "Skor yaklaşık aynı kaldı." : "Apne skoru " + (d > 0 ? "yükseldi." : "azaldı."));
  }

  function render() {
    state.index = Math.max(0, Math.min(state.index, record().points.length-1));
    const p = point();
    byId("minute-slider").max = record().points.length-1;
    byId("minute-slider").value = state.index;
    byId("minute-slider").setAttribute("aria-valuetext", (p.minute+1)+". dakika, "+period(p.minute));
    text("minute-label", (p.minute+1) + ". dakika · " + period(p.minute));
    byId("previous-minute").disabled = state.index === 0;
    byId("next-minute").disabled = state.index === record().points.length-1;
    byId("hrv-values").innerHTML = p.hrv.map((v,f) => `<div class="hrv-cell"><span>${data.features[f].name}</span><strong>${v === null ? "—" : fmt(v*data.features[f].factor)} <small>${data.features[f].unit}</small></strong></div>`).join("");
    ecgChart(p);
    historyChart(p);
    scoreCards(p);
    document.body.dataset.record = record().id;
    document.body.dataset.minute = p.minute;
  }

  data.records.forEach((r,i) => byId("record-select").add(new Option(r.id, String(i))));
  byId("record-select").addEventListener("change", event => { stop(); state.record = Number(event.target.value); state.index = 15; render(); });
  byId("minute-slider").addEventListener("input", event => { stop(); state.index = Number(event.target.value); render(); });
  byId("feature-select").addEventListener("change", event => { state.feature = Number(event.target.value); render(); });
  byId("previous-minute").addEventListener("click", () => { stop(); state.index--; render(); });
  byId("next-minute").addEventListener("click", () => { stop(); state.index++; render(); });
  byId("play-button").addEventListener("click", () => {
    if (timer !== null) { stop(); return; }
    if (state.index >= record().points.length-1) { state.index = 0; render(); }
    text("play-button", "Ⅱ Duraklat");
    byId("play-button").setAttribute("aria-pressed", "true");
    timer = setInterval(() => {
      state.index++;
      render();
      if (state.index >= record().points.length-1) stop();
    },1500);
  });
  all("[data-stage]").forEach(tab => {
    tab.addEventListener("click", () => showStage(Number(tab.dataset.stage)));
    tab.addEventListener("keydown", event => {
      let next = null;
      if (event.key === "ArrowRight") next = state.stage % 3 + 1;
      if (event.key === "ArrowLeft") next = (state.stage+1) % 3 + 1;
      if (event.key === "Home") next = 1;
      if (event.key === "End") next = 3;
      if (next !== null) { event.preventDefault(); showStage(next, true); }
    });
  });
  all("[data-go]").forEach(button => button.addEventListener("click", () => showStage(Number(button.dataset.go), true)));
  all("[data-result-bar]").forEach(bar => { bar.style.width = Number(bar.dataset.resultBar.replace(",",".")) + "%"; });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  window.addEventListener("hashchange", () => showStage(Number(Object.keys(names).find(k => "#"+names[k] === location.hash)) || 1));
  render();
  showStage(Number(Object.keys(names).find(k => "#"+names[k] === location.hash)) || 1);
})();
