# WasteVision — распознавание отходов по фото в браузере

Сфотографируйте предмет — сайт покажет **материал** (пластик, бумага, стекло, металл, органика, опасное, прочее) и контейнер.
Всё работает на вашем телефоне через onnxruntime-web: **фото никуда не отправляются**.

Открыть: https://khursandatajanovai.github.io/waste-vision-site/ (камере нужен HTTPS — Pages его даёт).

Это только собранный сайт и модели. Исходники и обучение — в отдельном закрытом репозитории.

## Что внутри
- `index.html`, `app.js`, `style.css` — страница; `ort/` — рантайм onnxruntime-web 1.22.0;
- `models/` — модели в формате ONNX;
- `waste-rules.json`, `materials.json` — правила «класс → материал → контейнер».

## Лицензии
- Модели получены дообучением Ultralytics YOLO11 — лицензия **AGPL-3.0** (https://github.com/ultralytics/ultralytics). Веса в `models/` распространяются на тех же условиях.
- onnxruntime-web — MIT (Microsoft).
- Данные: TrashNet — MIT (Thung & Yang); TACO — CC BY 4.0.
