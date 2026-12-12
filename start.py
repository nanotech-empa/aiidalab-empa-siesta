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
        .siesta-feature:hover img {{ opacity: 0.8; }}
        .siesta-feature img {{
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
                 alt="Geometry optimization"
                 style="width:80px !important; height:80px !important;" />
            <div class="siesta-feature-label">New calculation</div>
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
