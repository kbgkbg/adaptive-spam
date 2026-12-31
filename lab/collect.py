"""Local desktop entry for the existing, frozen prospective study."""

import os
from datetime import date, timedelta

from .prospective import DAYS, clean, collect

KINDS = {
    "스팸": "spam",
    "정상 인증": "auth",
    "정상 결제": "payment",
    "정상 은행": "bank",
    "정상 배송": "delivery",
    "정상 예약": "booking",
    "기타 정상": "other",
}


def status(today, additions=()):
    return collect(today, additions)[1]


def entry(day, kind, body, confirmed):
    if kind not in KINDS or not confirmed:
        raise ValueError("Confirm a classification")
    category = KINDS[kind]
    return clean(
        {
            "body": body,
            "received_on": day,
            "confirmed": True,
            "label": "spam" if category == "spam" else "normal",
            "category": category,
        }
    )


def describe(info):
    n = sum(info["categories"].values())
    if info["finalized"]:
        return f"평가 완료  ·  {n}건"
    if info["start"] is None:
        return "등록 0건  ·  첫 문자 수신일부터 14일간 집계합니다."
    last = date.fromisoformat(info["start"]) + timedelta(days=DAYS - 1)
    return f"등록 {n}건  ·  {info['start']} ~ {last}  ·  {info['evaluate_from']}부터 평가 가능"


class Form:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        root.title("adaptive-spam  ·  문자 등록")
        root.configure(bg="#f4f6fa")
        root.minsize(610, 510)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        box = tk.Frame(root, bg="white", padx=26, pady=22)
        box.grid(padx=16, pady=16, sticky="nsew")
        box.columnconfigure(1, weight=1)
        box.rowconfigure(6, weight=1)

        def label(text, row, size=11, color="#172c44", **kw):
            widget = tk.Label(
                box,
                text=text,
                font=("Sans", size),
                bg="white",
                fg=color,
                anchor="w",
                justify="left",
                **kw,
            )
            widget.grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)
            return widget

        label("adaptive-spam     /     14일 평가", 0, 10, "#226753")
        label("새 문자 등록", 1, 18)
        info = status(date.today())
        self.summary = label(describe(info), 2, 10, "#435877")
        self.day = tk.StringVar(value=date.today().isoformat())
        self.kind = tk.StringVar()
        self.confirmed = tk.BooleanVar()
        for row, text in [(3, "수신일"), (4, "문자 유형")]:
            tk.Label(box, text=text, bg="white", fg="#172c44").grid(
                row=row, column=0, sticky="w", padx=(0, 20), pady=7
            )
        ttk.Entry(box, textvariable=self.day).grid(row=3, column=1, sticky="ew")
        ttk.Combobox(
            box, textvariable=self.kind, values=list(KINDS), state="readonly"
        ).grid(row=4, column=1, sticky="ew")
        label(
            "이름·주소·인증번호·전화번호·링크는 가리고 [국제발신] 표기는 남겨 주세요.",
            5,
            10,
        )
        self.body = tk.Text(
            box,
            height=6,
            width=48,
            wrap="word",
            font=("Sans", 12),
            padx=10,
            pady=8,
            exportselection=False,
            undo=False,
            highlightthickness=1,
        )
        self.body.grid(row=6, column=0, columnspan=2, sticky="nsew")
        tk.Checkbutton(
            box,
            bg="white",
            text="직접 수신한 문자이며 유형을 확인하고 개인정보를 가렸습니다.",
            variable=self.confirmed,
            anchor="w",
        ).grid(row=7, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.note = label(
            "이 PC에 정규화한 본문을 저장합니다. 수집 중에는 판정을 표시하지 않습니다.",
            8,
            10,
            "#576579",
        )
        self.button = tk.Button(
            box,
            text="이 PC에 저장",
            bg="#19634f",
            fg="white",
            pady=7,
            command=self.submit,
        )
        self.button.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        if info["finalized"]:
            self.button.configure(text="평가 완료", state="disabled")
            self.body.configure(state="disabled")

    def submit(self):
        try:
            row = entry(
                self.day.get().strip(),
                self.kind.get(),
                self.body.get("1.0", "end-1c"),
                self.confirmed.get(),
            )
            info = status(date.today(), [row])
        except (ValueError, TypeError):
            self.note.configure(
                text="수신일(YYYY-MM-DD), 14일 범위, 문자 유형, 본문과 확인란을 점검해 주세요.",
                fg="#9b3527",
            )
            return
        except (OSError, KeyError):
            self.note.configure(
                text="평가 파일을 확인할 수 없습니다. 저장 상태를 확인해 주세요.",
                fg="#9b3527",
            )
            return
        self.body.delete("1.0", "end")
        self.confirmed.set(False)
        self.kind.set("")
        self.day.set(date.today().isoformat())
        self.summary.configure(text=describe(info))
        self.note.configure(
            text="저장했습니다. 창을 닫거나 다음 문자를 등록하세요.", fg="#19634f"
        )


def main():
    import tkinter as tk

    os.umask(0o077)
    root = tk.Tk()
    Form(root)
    root.mainloop()


if __name__ == "__main__":
    main()
