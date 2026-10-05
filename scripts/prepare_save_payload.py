import json

nb_text = open("notebooks/getting-started-gemma-4-developer-agent.ipynb", encoding="utf-8").read()

req = {
    "id": 136763635,
    "hasId": True,
    "slug": "getting-started-gemma-4-developer-agent",
    "hasSlug": True,
    "newTitle": "Getting Started - Gemma 4 Developer Agent",
    "hasNewTitle": True,
    "text": nb_text,
    "hasText": True,
    "language": "python",
    "hasLanguage": True,
    "kernelType": "notebook",
    "hasKernelType": True,
    "kernelExecutionType": "SaveAndRunAll",
    "hasKernelExecutionType": True,
    "enableGpu": True,
    "hasEnableGpu": True,
    "enableInternet": False,
    "hasEnableInternet": True,
    "enableTpu": False,
    "hasEnableTpu": True,
    "machineShape": "NvidiaL4",
    "hasMachineShape": True,
    "isPrivate": True,
    "hasIsPrivate": True,
    "competitionDataSources": ["gemma-4-developer-agent"],
    "datasetDataSources": ["metric/gemma-4-developer-agent-wheelhouse"],
    "modelDataSources": ["google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"],
    "categoryIds": ["gpu"]
}

with open("scripts/save_payload.json", "w", encoding="utf-8") as f:
    json.dump({"request": req}, f)

print("Saved payload successfully.")
