<script setup>
import { computed } from 'vue';
import { useLayout } from '@/layout/composables/layout';

const { layoutConfig, onMenuToggle } = useLayout();
const logoUrl = computed(() => `layout/images/${layoutConfig.darkTheme.value ? 'logo-white' : 'logo-dark'}.svg`);
</script>

<template>
    <div class="layout-topbar">
        <router-link to="/" class="layout-topbar-logo">
            <img :src="logoUrl" alt="LA Traffic Forecast" />
            <span>LA Traffic Forecast</span>
        </router-link>
        <button class="p-link layout-menu-button layout-topbar-button" @click="onMenuToggle()">
            <i class="pi pi-bars"></i>
        </button>
        <div class="topbar-status"><i class="pi pi-circle-fill"></i> Offline evaluation snapshot</div>
    </div>
</template>

<style scoped>
.topbar-status { margin-left: auto; display: flex; align-items: center; gap: .45rem; color: var(--text-color-secondary); font-size: .78rem; font-weight: 600; }
.topbar-status .pi { color: #12b76a; font-size: .55rem; }
@media (max-width: 520px) { .topbar-status { display: none; } }
</style>
