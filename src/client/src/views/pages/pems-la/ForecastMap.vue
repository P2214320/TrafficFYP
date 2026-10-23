<template>
    <section class="forecast-page">
        <header class="page-heading">
            <div>
                <p class="eyebrow">PEMS LA · OFFLINE TEST SNAPSHOT</p>
                <h1>Los Angeles freeway traffic forecast</h1>
                <p>Explore detector locations or historical traffic intensity, then select a detector to inspect its next 12-hour flow forecast.</p>
            </div>
            <span class="coverage-chip"><i class="pi pi-map-marker"></i>{{ stationCount.toLocaleString() }} monitored segments</span>
        </header>

        <div v-if="loadError" class="error-banner"><i class="pi pi-exclamation-triangle"></i>{{ loadError }}</div>

        <div class="dashboard-grid">
            <article class="map-card">
                <div class="map-toolbar">
                    <div class="map-source"><i class="pi pi-map"></i>Caltrans SHN road geometry</div>
                    <div class="map-switcher" aria-label="Map display mode">
                        <button :class="{ active: displayMode === 'detectors' }" @click="setDisplayMode('detectors')"><i class="pi pi-map-marker"></i>Sensor distribution</button>
                        <button :class="{ active: displayMode === 'heat' }" @click="setDisplayMode('heat')"><i class="pi pi-chart-bar"></i>Historical flow heat</button>
                    </div>
                </div>
                <div class="map-legend">
                    <template v-if="displayMode === 'detectors'"><i class="detector-dot"></i>Each blue point is a PeMS traffic detector <b></b> selected road geometry</template>
                    <template v-else><span class="heat-label">Low flow</span><span class="heat-scale"></span><span class="heat-label">High flow</span><span class="heat-caption">Observed flow at selected time · vehicles / 5 min</span></template>
                </div>
                <div v-if="displayMode === 'heat'" class="heat-timeline">
                    <div class="timeline-heading">
                        <span><i class="pi pi-history"></i>Observed historical flow</span>
                        <strong>{{ heatTimestamp }}</strong>
                    </div>
                    <div v-if="loadingHeat" class="timeline-loading"><ProgressSpinner strokeWidth="4" />Loading 24-hour history...</div>
                    <template v-else-if="heatFrames">
                        <button class="timeline-step" type="button" aria-label="Previous 5-minute interval" :disabled="heatFrameIndex === 0" @click="moveHeatFrame(-1)"><i class="pi pi-angle-left"></i></button>
                        <input v-model.number="heatFrameIndex" type="range" min="0" :max="heatFrames.timestamps.length - 1" step="1" aria-label="Historical flow time slider" @input="refreshDetectorStyles" />
                        <button class="timeline-step" type="button" aria-label="Next 5-minute interval" :disabled="heatFrameIndex === heatFrames.timestamps.length - 1" @click="moveHeatFrame(1)"><i class="pi pi-angle-right"></i></button>
                        <div class="timeline-range"><span>24h ago</span><span>Forecast start</span></div>
                    </template>
                    <span v-else class="timeline-loading">History data unavailable.</span>
                </div>
                <div ref="mapContainer" class="leaflet-map" aria-label="Los Angeles freeway detector map"></div>
                <div v-if="loadingMap" class="map-loading"><ProgressSpinner strokeWidth="4" /><span>Loading road network…</span></div>
            </article>

            <aside class="detail-panel" aria-live="polite">
                <section class="station-card">
                    <template v-if="selectedStation">
                        <p class="eyebrow">SELECTED MONITORING SEGMENT</p>
                        <h2>I-{{ selectedStation.freeway }} · {{ selectedStation.direction }}bound</h2>
                        <p class="station-id">Representative detector {{ selectedStation.station_id }}</p>
                        <dl>
                            <div><dt>Postmile</dt><dd>{{ selectedStation.abs_pm }}</dd></div>
                            <div><dt>24h mean flow</dt><dd>{{ Math.round(selectedStation.history_mean_flow) }} vehicles / 5 min</dd></div>
                            <div><dt>Road match</dt><dd><span :class="['match-tag', selectedStation.match_status]">{{ selectedStation.match_status === 'matched' ? 'SHN matched' : 'Detector point' }}</span></dd></div>
                        </dl>
                    </template>
                    <template v-else><p class="eyebrow">SELECT A DETECTOR</p><h2>Click any map marker</h2><p class="station-id">Its next 12-hour traffic-flow forecast will appear here.</p></template>
                </section>

                <section class="chart-section">
                    <header class="chart-heading"><div><p class="eyebrow">TRAFFIC FLOW</p><h2>{{ selectedStation ? `I-${selectedStation.freeway} ${selectedStation.direction} · next 12h` : 'Forecast chart' }}</h2></div><span>5-minute intervals</span></header>
                    <p class="chart-note">Grey: 24h history · Orange: Transformer · Blue: actual test value · Dashed: 24h baseline</p>
                    <div v-if="!selectedStation" class="chart-empty"><i class="pi pi-map-marker"></i><span>Select a detector on the map to view its next 12-hour forecast.</span></div>
                    <div v-else-if="loadingForecast" class="chart-loading"><ProgressSpinner strokeWidth="4" />Loading forecast…</div>
                    <Chart v-else type="line" :data="chartData" :options="chartOptions" class="forecast-chart" />
                    <p v-if="selectedStation" class="snapshot-note"><i class="pi pi-clock"></i>Forecast begins 31 Jan 2026, 11:10 · Actual values are shown for offline evaluation only.</p>
                </section>
            </aside>
        </div>

        <footer>Map tiles © <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap contributors</a> · Road geometry: Caltrans SHN · Traffic data: Caltrans PeMS</footer>
    </section>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue';
import L from 'leaflet';

const mapContainer = ref(null);
const loadingMap = ref(true);
const loadingForecast = ref(false);
const loadError = ref('');
const stationCount = ref(0);
const selectedStation = ref(null);
const forecast = ref(null);
const displayMode = ref('detectors');
const heatFrames = ref(null);
const heatFrameIndex = ref(0);
const loadingHeat = ref(false);
const STATIC_ROOT = `${import.meta.env.BASE_URL}pems-la`;
const FORECAST_START = new Date(2026, 0, 31, 11, 10, 0);

let map;
let pointLayer;
let selectedRoadLayer;
let heatLower = 0;
let heatUpper = 1;
const detectorMap = new Map();
const roadsByObjectId = new Map();
const stationFramePositions = new Map();

const heatTimestamp = computed(() => {
    const timestamp = heatFrames.value?.timestamps?.[heatFrameIndex.value];
    return timestamp ? timestamp.slice(5, 16).replace('T', ' ') : 'Loading history...';
});

const chartLabels = computed(() => Array.from({ length: 432 }, (_, position) => {
    const timestamp = new Date(FORECAST_START.getTime() + (position - 288) * 300000);
    return `${String(timestamp.getMonth() + 1).padStart(2, '0')}/${String(timestamp.getDate()).padStart(2, '0')} ${String(timestamp.getHours()).padStart(2, '0')}:${String(timestamp.getMinutes()).padStart(2, '0')}`;
}));

const chartData = computed(() => {
    if (!forecast.value) return { labels: chartLabels.value, datasets: [] };
    const before = Array(288).fill(null);
    const after = Array(144).fill(null);
    return { labels: chartLabels.value, datasets: [
        { label: '24-hour history', data: [...forecast.value.history, ...after], borderColor: '#667085', borderWidth: 1.8, pointRadius: 0, tension: .22 },
        { label: 'Transformer forecast', data: [...before, ...forecast.value.transformer_prediction], borderColor: '#ef6c42', borderWidth: 2.3, pointRadius: 0, tension: .22 },
        { label: 'Actual test value', data: [...before, ...forecast.value.actual], borderColor: '#287dc1', borderWidth: 1.9, pointRadius: 0, tension: .22 },
        { label: '24-hour seasonal baseline', data: [...before, ...forecast.value.seasonal_baseline], borderColor: '#e9a43a', borderDash: [6, 4], borderWidth: 1.7, pointRadius: 0, tension: .22 }
    ] };
});

const chartOptions = {
    responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
    plugins: { legend: { display: false }, tooltip: { callbacks: { label: (context) => `${context.dataset.label}: ${Math.round(context.parsed.y)} vehicles / 5 min` } } },
    scales: { x: { ticks: { maxTicksLimit: 6, color: '#667085' }, grid: { color: 'rgba(16,24,40,.06)' } }, y: { beginAtZero: true, ticks: { color: '#667085' }, grid: { color: 'rgba(16,24,40,.08)' }, title: { display: true, text: 'Vehicles / 5 min', color: '#667085' } } }
};

function heatColor(value) {
    const normalized = Math.max(0, Math.min(1, (value - heatLower) / (heatUpper - heatLower || 1)));
    if (normalized < .33) return '#2e90fa';
    if (normalized < .66) return '#fdb022';
    return '#f04438';
}

function historicalFlow(stationId, fallback) {
    const position = stationFramePositions.get(String(stationId));
    const frame = heatFrames.value?.flows?.[heatFrameIndex.value];
    return Number(position === undefined || !frame ? fallback : frame[position]);
}

function detectorStyle(feature) {
    const selected = feature.properties.station_id === selectedStation.value?.station_id;
    if (selected) return { radius: 7, color: '#ffffff', weight: 2.5, fillColor: '#f79009', fillOpacity: 1 };
    if (displayMode.value === 'heat') {
        const value = historicalFlow(feature.properties.station_id, feature.properties.history_mean_flow || 0);
        const intensity = Math.max(0, Math.min(1, (value - heatLower) / (heatUpper - heatLower || 1)));
        return { radius: 4 + intensity * 3.5, color: '#ffffff', weight: .7, fillColor: heatColor(value), fillOpacity: .86 };
    }
    return { radius: 3.7, color: '#155eef', weight: 1, fillColor: '#2e90fa', fillOpacity: .9 };
}

function refreshDetectorStyles() { pointLayer?.eachLayer((layer) => layer.setStyle(detectorStyle(layer.feature))); }
function moveHeatFrame(step) {
    if (!heatFrames.value) return;
    heatFrameIndex.value = Math.max(0, Math.min(heatFrames.value.timestamps.length - 1, heatFrameIndex.value + step));
    refreshDetectorStyles();
}

async function loadHeatFrames() {
    if (heatFrames.value || loadingHeat.value) return;
    loadingHeat.value = true;
    try {
        const response = await fetch(`${STATIC_ROOT}/historical-flow-frames.json`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json();
        if (payload.station_ids?.length !== stationCount.value || payload.flows?.length !== 288) throw new Error('The historical-flow snapshot is incomplete.');
        payload.station_ids.forEach((stationId, position) => stationFramePositions.set(String(stationId), position));
        heatFrames.value = payload;
        heatFrameIndex.value = payload.timestamps.length - 1;
        heatLower = Number(payload.color_scale?.p05 ?? heatLower);
        heatUpper = Number(payload.color_scale?.p95 ?? heatUpper);
        refreshDetectorStyles();
    } catch (error) {
        displayMode.value = 'detectors';
        loadError.value = `Unable to load historical flow data. ${error.message}`;
    } finally {
        loadingHeat.value = false;
    }
}

async function setDisplayMode(mode) {
    displayMode.value = mode;
    if (mode === 'heat') await loadHeatFrames();
    refreshDetectorStyles();
}

function highlightRoad(stationId) {
    selectedRoadLayer.clearLayers();
    const roadId = detectorMap.get(stationId)?.shn_object_id;
    const road = roadId ? roadsByObjectId.get(String(roadId)) : null;
    if (road) L.geoJSON(road, { style: { color: '#f79009', weight: 6, opacity: .95, lineCap: 'round' } }).addTo(selectedRoadLayer);
}

async function selectStation(feature, pan = false) {
    const station = { ...feature.properties, ...(detectorMap.get(feature.properties.station_id) || { match_status: 'unmatched' }) };
    selectedStation.value = station;
    refreshDetectorStyles();
    highlightRoad(station.station_id);
    if (pan) map.flyTo([station.latitude, station.longitude], Math.max(map.getZoom(), 11), { duration: .55 });
    loadingForecast.value = true;
    try {
        const response = await fetch(`${STATIC_ROOT}/forecasts/${station.station_id}.json`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        forecast.value = await response.json();
    } catch (error) {
        forecast.value = null;
        loadError.value = `Unable to load detector ${station.station_id}'s forecast (${error.message}).`;
    } finally { loadingForecast.value = false; }
}

async function loadMap() {
    // The initial map uses only the three base artifacts.  Forecasts and the
    // historical heat-map frames are both fetched only after user interaction.
    const responses = await Promise.all([fetch(`${STATIC_ROOT}/stations.geojson`), fetch(`${STATIC_ROOT}/road-network.geojson`), fetch(`${STATIC_ROOT}/detector-road-map.json`)]);
    if (responses.some((response) => !response.ok)) throw new Error('A local map-data file could not be loaded.');
    const [stations, roads, mapping] = await Promise.all(responses.map((response) => response.json()));
    stationCount.value = stations.features.length;
    const flowValues = stations.features.map((feature) => Number(feature.properties.history_mean_flow || 0)).sort((a, b) => a - b);
    heatLower = flowValues[Math.floor(flowValues.length * .05)];
    heatUpper = flowValues[Math.floor(flowValues.length * .95)];
    Object.entries(mapping.stations).forEach(([id, value]) => detectorMap.set(id, value));
    roads.features.forEach((feature) => roadsByObjectId.set(String(feature.properties.OBJECTID), feature));
    L.geoJSON(roads, { style: { color: '#667085', weight: 2.1, opacity: .66, lineCap: 'round' }, interactive: false }).addTo(map);
    selectedRoadLayer = L.layerGroup().addTo(map);
    pointLayer = L.geoJSON(stations, { pointToLayer: (feature, latlng) => L.circleMarker(latlng, detectorStyle(feature)), onEachFeature: (feature, layer) => {
        layer.bindTooltip(`I-${feature.properties.freeway} ${feature.properties.direction} · Detector ${feature.properties.station_id}`, { direction: 'top', offset: [0, -5] });
        layer.on('click', () => selectStation(feature, true));
    } }).addTo(map);
}

onMounted(async () => {
    await nextTick();
    map = L.map(mapContainer.value, { preferCanvas: true }).setView([34.0522, -118.2437], 9.5);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>' }).addTo(map);
    try { await loadMap(); } catch (error) { loadError.value = `Unable to load local map data. ${error.message}`; } finally { loadingMap.value = false; }
});
onBeforeUnmount(() => map?.remove());
</script>

<style scoped>
.forecast-page{max-width:1580px;margin:0 auto}.page-heading{display:flex;justify-content:space-between;gap:1.5rem;align-items:flex-start;margin:.15rem 0 1.25rem}.eyebrow{margin:0 0 .42rem;color:#175cd3;font-size:.72rem;font-weight:800;letter-spacing:.095em}h1,h2{margin:0;color:#101828;letter-spacing:-.03em}h1{font-size:clamp(1.65rem,3vw,2.3rem)}.page-heading p:not(.eyebrow){max-width:750px;margin:.55rem 0 0;color:#667085;line-height:1.5}.coverage-chip{border:1px solid #d0d5dd;border-radius:999px;padding:.55rem .8rem;color:#344054;white-space:nowrap;font-size:.84rem;font-weight:700}.coverage-chip i{margin-right:.4rem;color:#2e90fa}.error-banner{display:flex;gap:.55rem;margin-bottom:1rem;padding:.85rem 1rem;color:#b42318;background:#fef3f2;border:1px solid #fecdca;border-radius:.6rem}.dashboard-grid{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(390px,.8fr);gap:1.1rem;align-items:stretch}.map-card,.detail-panel{overflow:hidden;border:1px solid #eaecf0;border-radius:.8rem;background:#fff;box-shadow:0 1px 3px rgba(16,24,40,.06)}.map-card{position:relative;min-height:680px}.map-toolbar{display:flex;align-items:center;justify-content:space-between;gap:.7rem;padding:.7rem .9rem;border-bottom:1px solid #eaecf0;color:#475467;font-size:.8rem;font-weight:650}.map-source .pi{margin-right:.35rem;color:#2e90fa}.map-switcher{display:flex;gap:.35rem}.map-switcher button{border:1px solid #d0d5dd;border-radius:.4rem;padding:.38rem .55rem;color:#475467;background:#fff;font:inherit;font-size:.74rem;cursor:pointer}.map-switcher button:hover,.map-switcher button.active{border-color:#84adff;color:#175cd3;background:#eff8ff}.map-switcher .pi{margin-right:.25rem}.map-legend{display:flex;align-items:center;min-height:34px;padding:.45rem .9rem;border-bottom:1px solid #eaecf0;color:#667085;font-size:.73rem}.detector-dot{width:8px;height:8px;margin-right:.35rem;border-radius:50%;background:#2e90fa}.map-legend b{display:inline-block;width:14px;height:4px;margin:0 .35rem .05rem .8rem;border-radius:4px;background:#f79009}.heat-label{font-size:.7rem}.heat-scale{width:90px;height:7px;margin:0 .45rem;border-radius:999px;background:linear-gradient(90deg,#2e90fa,#fdb022,#f04438)}.heat-caption{margin-left:auto;font-size:.69rem}.leaflet-map{height:584px;width:100%;background:#edf2f7}.map-loading,.chart-loading{display:flex;gap:.7rem;align-items:center;justify-content:center;color:#475467}.map-loading{position:absolute;inset:0;background:rgba(255,255,255,.82);z-index:500}.map-loading :deep(.p-progress-spinner),.chart-loading :deep(.p-progress-spinner){width:2rem;height:2rem}.detail-panel{display:flex;flex-direction:column}.station-card{padding:1.25rem 1.25rem .75rem}.station-id{margin:.3rem 0 1rem;color:#667085;font-size:.85rem}.station-card dl{margin:0}.station-card dl div{display:flex;justify-content:space-between;gap:1rem;padding:.62rem 0;border-top:1px solid #eaecf0}.station-card dt{color:#667085;font-size:.8rem}.station-card dd{margin:0;color:#344054;text-align:right;font-size:.8rem;font-weight:700}.match-tag{padding:.22rem .42rem;border-radius:999px;font-size:.7rem}.match-tag.matched{color:#067647;background:#ecfdf3}.match-tag.unmatched{color:#b54708;background:#fffaeb}.chart-section{display:flex;min-height:0;flex:1;flex-direction:column;padding:1rem 1.25rem 1.1rem;border-top:1px solid #eaecf0}.chart-heading{display:flex;justify-content:space-between;gap:.7rem;align-items:flex-start}.chart-heading h2{font-size:1.1rem}.chart-heading>span{padding:.3rem .45rem;border:1px solid #d0d5dd;border-radius:999px;color:#475467;font-size:.7rem;white-space:nowrap}.chart-note{margin:.6rem 0 .2rem;color:#667085;font-size:.7rem;line-height:1.4}.forecast-chart{height:365px;min-height:260px;flex:1}.chart-loading{height:365px;flex:1}.snapshot-note{display:flex;gap:.35rem;margin:.65rem 0 0;color:#667085;font-size:.7rem;line-height:1.35}footer{margin:1rem 0 .2rem;color:#98a2b3;font-size:.75rem}footer a{color:inherit}@media(max-width:1150px){.dashboard-grid{grid-template-columns:1fr}.map-card{min-height:520px}.leaflet-map{height:430px}.detail-panel{min-height:590px}}@media(max-width:680px){.page-heading{flex-direction:column}.map-toolbar{align-items:flex-start;flex-direction:column}.map-switcher{width:100%}.map-switcher button{flex:1}.heat-caption{display:none}.chart-section,.station-card{padding-left:1rem;padding-right:1rem}.chart-heading{flex-direction:column}.forecast-chart{height:320px}.leaflet-map{height:400px}}
</style>
<style scoped>
.heat-timeline { padding: .65rem .9rem .55rem; border-bottom: 1px solid #eaecf0; background: #fcfcfd; }
.timeline-heading { display: flex; justify-content: space-between; gap: .75rem; margin-bottom: .45rem; color: #475467; font-size: .73rem; }
.timeline-heading i { margin-right: .32rem; color: #175cd3; }
.timeline-heading strong { color: #101828; font-variant-numeric: tabular-nums; }
.timeline-loading { display: flex; min-height: 34px; align-items: center; justify-content: center; gap: .5rem; color: #667085; font-size: .73rem; }
.timeline-loading :deep(.p-progress-spinner) { width: 1.2rem; height: 1.2rem; }
.heat-timeline input { width: calc(100% - 70px); margin-right: .35rem; vertical-align: middle; accent-color: #175cd3; }
.timeline-step { width: 28px; height: 28px; margin-right: .35rem; border: 1px solid #d0d5dd; border-radius: .35rem; color: #344054; background: #fff; cursor: pointer; }
.timeline-step:disabled { opacity: .45; cursor: not-allowed; }
.timeline-range { display: flex; justify-content: space-between; margin: 0 33px; color: #98a2b3; font-size: .65rem; }
.chart-empty { display: flex; height: 365px; min-height: 260px; flex: 1; flex-direction: column; align-items: center; justify-content: center; gap: .7rem; padding: 1rem; color: #667085; text-align: center; font-size: .85rem; }
.chart-empty i { color: #2e90fa; font-size: 1.5rem; }
</style>
