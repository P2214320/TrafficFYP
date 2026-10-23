<script setup>
import { ref } from 'vue';
import AppMenuItem from './AppMenuItem.vue';

const model = ref([
    {
        label: 'LA Traffic Forecast',
        items: [
            { label: 'Forecast Map', icon: 'pi pi-fw pi-map', to: '/' },
            { label: 'Model Performance', icon: 'pi pi-fw pi-chart-line', to: '/metrics' },
            { label: 'Project Overview', icon: 'pi pi-fw pi-info-circle', to: '/about' }
        ]
    }
]);
</script>

<template>
    <ul class="layout-menu">
        <template v-for="(item, i) in model" :key="item.label">
            <app-menu-item :item="item" :index="i"></app-menu-item>
        </template>
    </ul>
</template>
