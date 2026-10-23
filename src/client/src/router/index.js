import { createRouter, createWebHashHistory } from 'vue-router';
import AppLayout from '@/layout/AppLayout.vue';

const router = createRouter({
    history: createWebHashHistory(),
    routes: [
        {
            path: '/',
            component: AppLayout,
            children: [
                { path: '/', name: 'laForecastMap', component: () => import('@/views/pages/pems-la/ForecastMap.vue') },
                { path: '/metrics', name: 'laModelMetrics', component: () => import('@/views/pages/pems-la/ModelMetrics.vue') },
                { path: '/about', name: 'laProjectInfo', component: () => import('@/views/pages/pems-la/ProjectInfo.vue') }
            ]
        },
        { path: '/:pathMatch(.*)*', redirect: '/' }
    ]
});

export default router;
