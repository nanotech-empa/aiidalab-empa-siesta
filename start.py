from html import escape

import ipywidgets as ipw


def get_start_widget(appbase, jupbase):
    appbase = escape(appbase.rstrip("/"), quote=True)
    directory = appbase.rsplit("/", 1)[-1]
    logos = f"{escape(jupbase.rstrip('/'), quote=True)}/files/apps/{directory}/miscellaneous/logos"

    return ipw.HTML(f"""
    <style>
        .siesta-logo {{ border: 0; }}
        .siesta-logo img {{
            width: 233px !important;
            height: auto !important;
            margin-bottom: 20px;
        }}
        .siesta-features {{
            display: flex;
            flex-wrap: wrap;
            gap: 16px;
            margin-top: 8px;
            justify-content: center;
        }}
        .siesta-feature {{
            display: flex;
            flex-direction: column;
            align-items: center;
            text-decoration: none;
            color: #2c3e50;
            padding: 10px 16px;
            width: 160px;
            box-sizing: border-box;
        }}
        .siesta-feature:hover {{ opacity: 0.8; }}
        .siesta-feature img, .siesta-feature svg {{
            width: 80px !important;
            height: 80px !important;
            object-fit: contain !important;
            margin-bottom: 10px !important;
        }}
        .siesta-feature-label {{
            font-size: 14px;
            text-align: center;
            font-weight: bold;
            color: #2c3e50;
        }}
    </style>

    <div style="text-align: center;">
        <a class="siesta-logo"
           href="https://siesta-project.org/siesta"
           target="_blank">
            <img src="{logos}/siesta-logo.png"
                 alt="SIESTA"
                 style="width:233px !important; height:auto !important;" />
        </a>
    </div>

    <div class="siesta-features">
        <a class="siesta-feature"
           href="{appbase}/submit_geometry_optimization.ipynb"
           target="_blank">
            <img src="{logos}/workbench.png"
                 alt="Single point or relaxation"
                 style="width:80px !important; height:80px !important;" />
            <div class="siesta-feature-label">New calculation</div>
        </a>
        <a class="siesta-feature"
           href="{appbase}/submit_geometry_optimization.ipynb?workflow=neb"
           target="_blank" title="Nudged elastic band">
            <svg viewBox="0 0 80 80" aria-hidden="true" fill="white" stroke="#245786" stroke-width="3.5">
                <path d="M8 59 C25 59 24 17 40 17 S55 51 72 51" fill="none"/>
                <circle cx="8" cy="59" r="5.5" fill="#245786"/>
                <circle cx="25" cy="38" r="5"/>
                <circle cx="40" cy="17" r="7" fill="#e58335" stroke="#c75a15"/>
                <circle cx="55" cy="34" r="5"/>
                <circle cx="72" cy="51" r="5.5" fill="#245786"/>
            </svg>
            <div class="siesta-feature-label">NEB</div>
        </a>
        <a class="siesta-feature"
           href="{appbase}/search.ipynb"
           target="_blank">
            <img src="{logos}/history.png"
                 alt="Search calculations"
                 style="width:80px !important; height:80px !important;" />
            <div class="siesta-feature-label">Calculation History</div>
        </a>
    </div>
    """)
