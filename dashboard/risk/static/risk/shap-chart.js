function renderShapChart(canvasId, data) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !data || data.length === 0) return;

    // Clean feature names: remove num__ / cat__ prefixes and underscores
    const cleanName = (raw) => raw
        .replace(/^num__/, '')
        .replace(/^cat__/, '')
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());

    const labels = data.map(d => cleanName(d.feature));
    const values = data.map(d => {
        if (d.shap_value !== undefined) return d.shap_value;
        if (d.importance !== undefined) return d.importance;
        return 0;
    });

    const backgroundColors = values.map(v => v >= 0 ? 'rgba(220, 53, 69, 0.8)' : 'rgba(25, 135, 84, 0.8)');
    const borderColors = values.map(v => v >= 0 ? 'rgba(220, 53, 69, 1)' : 'rgba(25, 135, 84, 1)');

    const textColor = getThemeColor('--text', '#e2e8f0');
    const tickColor = getThemeColor('--chart-tick', '#94a3b8');
    const gridColor = getThemeColor('--chart-grid', 'rgba(255, 255, 255, 0.1)');

    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Impact on default probability',
                data: values,
                backgroundColor: backgroundColors,
                borderColor: borderColors,
                borderWidth: 1,
                borderRadius: 4,
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                title: { display: true, text: 'Risk Drivers (SHAP-style)', color: textColor }
            },
            scales: {
                x: {
                    grid: { color: gridColor },
                    ticks: { color: tickColor }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: textColor }
                }
            }
        }
    });
}

function setGauge(percent) {
    const needle = document.querySelector('.gauge-needle');
    if (needle) {
        // 0% -> -90deg, 100% -> 90deg
        const angle = (percent / 100) * 180 - 90;
        needle.style.transform = `rotate(${angle}deg)`;
    }
}
