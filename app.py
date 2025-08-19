from flask import Flask, render_template, request
import io, base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from utils import (
    euler_method, derivative_forward, derivative_backward, derivative_central, derivative_richardson
)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/euler", methods=["GET", "POST"])
def euler():
    context = {"result_table_html": None, "plot_png": None, "error": None}
    if request.method == "POST":
        f_expr = request.form.get("f_expr", "x + y")
        try:
            x0 = float(request.form.get("x0", "0"))
            y0 = float(request.form.get("y0", "1"))
            xf = request.form.get("xf")
            h = request.form.get("h")
            n_steps = request.form.get("n_steps")

            xf = float(xf) if xf not in (None, "",) else None
            h = float(h) if h not in (None, "",) else None
            n_steps = int(n_steps) if n_steps not in (None, "",) else None

            result = euler_method(f_expr, x0, y0, xf=xf, h=h, n_steps=n_steps)
            rows = result["rows"]
            df = pd.DataFrame(rows, columns=["i", "x_i", "y_i", "f(x_i, y_i)"])
            context["result_table_html"] = df.to_html(index=False, classes="table table-striped table-sm")

            fig, ax = plt.subplots()
            ax.plot(df["x_i"], df["y_i"], marker="o")
            ax.set_xlabel("x")
            ax.set_ylabel("y (Euler)")
            ax.set_title("Método de Euler")
            buf = io.BytesIO()
            fig.tight_layout()
            fig.savefig(buf, format="png")
            context["plot_png"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            plt.close(fig)

        except Exception as e:
            context["error"] = str(e)

    return render_template("euler.html", **context)

@app.route("/derivadas", methods=["GET", "POST"])
def derivadas():
    context = {"value": None, "method": None, "error": None}
    if request.method == "POST":
        expr = request.form.get("expr", "sin(x)")
        method = request.form.get("method", "central")
        try:
            x = float(request.form.get("x", "0"))
            h = float(request.form.get("h", "1e-4"))
            if method == "forward":
                val = derivative_forward(expr, x, h)
            elif method == "backward":
                val = derivative_backward(expr, x, h)
            elif method == "central":
                val = derivative_central(expr, x, h)
            elif method == "richardson":
                val = derivative_richardson(expr, x, h)
            else:
                raise ValueError("Método no reconocido")
            context["value"] = val
            context["method"] = method
        except Exception as e:
            context["error"] = str(e)
    return render_template("derivadas.html", **context)

if __name__ == "__main__":
    app.run(debug=True)
