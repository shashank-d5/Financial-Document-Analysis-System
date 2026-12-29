"""Modern dark/light-compatible CSS theme for Financial Intelligence dashboard."""

CUSTOM_CSS = """
<style>
/* Typography & Layout */
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

/* Header Banner */
.fi-header {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 138, 158, 0.22);
    background: linear-gradient(135deg, rgba(15, 76, 129, 0.14) 0%, rgba(16, 185, 129, 0.08) 100%);
    margin-bottom: 1.25rem;
}
.fi-header h1 {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.fi-header p {
    margin: 0.35rem 0 0 0;
    opacity: 0.82;
    font-size: 0.95rem;
}

/* KPI Metric Card */
.fi-card {
    padding: 1.05rem 1.2rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 138, 158, 0.22);
    background-color: rgba(128, 138, 158, 0.06);
    height: 100%;
}
.fi-card-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.7;
    margin-bottom: 0.35rem;
}
.fi-card-value {
    font-size: 1.55rem;
    font-weight: 700;
    line-height: 1.2;
}
.fi-card-sub {
    font-size: 0.8rem;
    opacity: 0.72;
    margin-top: 0.3rem;
}

/* Badges */
.fi-badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-right: 0.35rem;
}
.fi-badge-green {
    background-color: rgba(16, 185, 129, 0.18);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.35);
}
.fi-badge-red {
    background-color: rgba(239, 68, 68, 0.18);
    color: #ef4444;
    border: 1px solid rgba(239, 68, 68, 0.35);
}
.fi-badge-amber {
    background-color: rgba(245, 158, 11, 0.18);
    color: #f59e0b;
    border: 1px solid rgba(245, 158, 11, 0.35);
}
.fi-badge-blue {
    background-color: rgba(59, 130, 246, 0.18);
    color: #3b82f6;
    border: 1px solid rgba(59, 130, 246, 0.35);
}
.fi-badge-neutral {
    background-color: rgba(148, 163, 184, 0.18);
    color: #94a3b8;
    border: 1px solid rgba(148, 163, 184, 0.35);
}

/* Passage Highlight Box */
.fi-passage {
    padding: 0.85rem 1rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 138, 158, 0.2);
    margin-bottom: 0.65rem;
    font-size: 0.91rem;
    line-height: 1.5;
}
.fi-passage-pos {
    border-left: 4px solid #10b981;
    background-color: rgba(16, 185, 129, 0.06);
}
.fi-passage-neg {
    border-left: 4px solid #ef4444;
    background-color: rgba(239, 68, 68, 0.06);
}
.fi-passage-neu {
    border-left: 4px solid #64748b;
    background-color: rgba(100, 116, 139, 0.06);
}
.fi-passage-meta {
    font-size: 0.78rem;
    opacity: 0.75;
    margin-bottom: 0.3rem;
    font-weight: 600;
}

/* Subtle section dividers */
.fi-section-title {
    font-size: 1.1rem;
    font-weight: 700;
    margin: 1rem 0 0.6rem 0;
    letter-spacing: -0.01em;
}
</style>
"""
