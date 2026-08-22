function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('credit-risk-theme', theme);
    const btn = document.querySelector('.theme-toggle');
    if (btn) {
        btn.innerHTML = theme === 'light'
            ? '<i class="bi bi-moon-fill me-1"></i> Dark'
            : '<i class="bi bi-sun-fill me-1"></i> Light';
    }
}

// Set the theme before any chart scripts run so getThemeColor() returns the right value.
const stored = localStorage.getItem('credit-risk-theme');
const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
const initialTheme = stored || (prefersDark ? 'dark' : 'light');
applyTheme(initialTheme);

function getThemeColor(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}
window.getThemeColor = getThemeColor;

function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(current === 'dark' ? 'light' : 'dark');
    window.location.reload();
}

document.addEventListener('DOMContentLoaded', function() {
    const btn = document.querySelector('.theme-toggle');
    if (btn) {
        btn.addEventListener('click', toggleTheme);
    }
});
