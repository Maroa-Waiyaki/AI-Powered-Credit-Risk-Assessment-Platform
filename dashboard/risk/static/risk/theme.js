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

function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(current === 'dark' ? 'light' : 'dark');
}

document.addEventListener('DOMContentLoaded', function() {
    const stored = localStorage.getItem('credit-risk-theme');
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const theme = stored || (prefersDark ? 'dark' : 'light');
    applyTheme(theme);

    const btn = document.querySelector('.theme-toggle');
    if (btn) {
        btn.addEventListener('click', toggleTheme);
    }
});
