
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from datetime import datetime

from jomlp import *
from jomlp.torch_converter import to_torch, copy_to_torch


# ==================================================
# Configuration
# ==================================================

RTOL = 1e-5
ATOL = 1e-7

CHECK_RESULTS = []


# ==================================================
# Model Conversion
# ==================================================

def create_torch_mlp(jomlp_model):
    torch_model = to_torch(jomlp_model).double()
    copy_to_torch(jomlp_model, torch_model)

    return torch_model


# ==================================================
# Comparison
# ==================================================

def compare(jomlp_model,
            torch_model,
            x,
            y,
            jomlp_optim,
            torch_optim,
            criterion,
            context,
            rtol=RTOL,
            atol=ATOL):

    torch_x = torch.as_tensor(x, dtype=torch.float64)
    torch_y = torch.as_tensor(y, dtype=torch.float64)

    def to_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()

        return np.asarray(value)

    def check(name, a, b):
        a = to_numpy(a)
        b = to_numpy(b)

        result = {
            "context": context,
            "name": name,
            "status": "FAIL",
            "max_abs_error": None,
            "reason": None
        }

        if a.shape != b.shape:
            result["reason"] = (
                f"Shape mismatch: {a.shape} != {b.shape}"
            )

        elif not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            result["reason"] = "Non-finite value"

        else:
            error = float(np.max(np.abs(a - b)))

            result["max_abs_error"] = error

            if np.allclose(a, b, rtol=rtol, atol=atol):
                result["status"] = "PASS"
            else:
                result["reason"] = "Numerical mismatch"

        CHECK_RESULTS.append(result)

        error_text = (
            f"{result['max_abs_error']:.3e}"
            if result["max_abs_error"] is not None
            else "N/A"
        )

        print(
            f"{name:15s} | "
            f"{error_text:>12s} | "
            f"{result['status']}"
        )

        if result["reason"] is not None:
            print(f"{'':15s} | {result['reason']}")

    # ----------------------------------------------
    # 1. Prediction
    # ----------------------------------------------

    jomlp_pred = jomlp_model.forward_prop(x)
    torch_pred = torch_model(torch_x)

    check("Prediction", jomlp_pred, torch_pred)

    # ----------------------------------------------
    # 2. Loss
    # ----------------------------------------------

    jomlp_loss = jomlp_model.compute_loss(jomlp_pred, y)

    if isinstance(criterion, nn.NLLLoss):
        torch_target = torch_y.argmax(dim=1).long()
        torch_loss = criterion(torch.log(torch_pred), torch_target)
    else:
        torch_loss = criterion(torch_pred, torch_y)

    check("Loss", jomlp_loss, torch_loss)

    # ----------------------------------------------
    # 3. Gradients
    # ----------------------------------------------

    jomlp_model.backward_prop(y)

    torch_optim.zero_grad()
    torch_loss.backward()

    torch_layers = [
        module for module in torch_model.modules()
        if isinstance(module, nn.Linear)
    ]

    for i, layer in enumerate(torch_layers, start=1):
        check(
            f"dW[{i}]",
            jomlp_model.dw[i],
            layer.weight.grad.T
        )

        check(
            f"dB[{i}]",
            jomlp_model.db[i],
            layer.bias.grad.reshape(1, -1)
        )

    # ----------------------------------------------
    # 4. Updated Parameters
    # ----------------------------------------------

    jomlp_optim.update(jomlp_model, x, y)
    torch_optim.step()

    for i, layer in enumerate(torch_layers, start=1):
        check(
            f"W[{i}]",
            jomlp_model.w[i],
            layer.weight.T
        )

        check(
            f"B[{i}]",
            jomlp_model.b[i],
            layer.bias.reshape(1, -1)
        )


# ==================================================
# Test Instances
# ==================================================

def init_instances():

    activations = [
        ReLU(),
        Sigmoid(),
        Tanh(),
        Identity()
    ]

    losses = [
        (MSE(), nn.MSELoss()),
        (BCE(), nn.BCELoss()),
        (CCE(), nn.NLLLoss())
    ]

    optimizers = [
        (
            SGD(alpha=0.01),
            lambda p: optim.SGD(p, lr=0.01)
        ),
        (
            Momentum(alpha=0.01, beta=0.9),
            lambda p: optim.SGD(p, lr=0.01, momentum=0.9)
        ),
        (
            NAG(alpha=0.01, beta=0.9),
            lambda p: optim.SGD(
                p, lr=0.01, momentum=0.9, nesterov=True
            )
        ),
        (
            AdaGrad(alpha=0.01, epsilon=1e-8),
            lambda p: optim.Adagrad(p, lr=0.01, eps=1e-8)
        ),
        (
            RMSProp(alpha=0.001, gamma=0.99, epsilon=1e-8),
            lambda p: optim.RMSprop(
                p, lr=0.001, alpha=0.99, eps=1e-8
            )
        ),
        (
            Adam(alpha=0.001),
            lambda p: optim.Adam(p, lr=0.001)
        )
    ]

    return activations, losses, optimizers


def get_criterion(loss):

    mapping = {
        MSE: nn.MSELoss,
        BCE: nn.BCELoss,
        CCE: nn.NLLLoss
    }

    return mapping[type(loss)]()


# ==================================================
# Dataset Tests
# ==================================================

def test_dataset(name,
                 x,
                 y,
                 layers,
                 default_activations,
                 default_loss,
                 allowed_losses=None):

    print("\n" + "=" * 50)
    print(f" {name}")
    print("=" * 50)

    activations, losses, optimizers = init_instances()

    # ----------------------------------------------
    # 1. Activation Tests
    # ----------------------------------------------

    for jo_act in activations:

        act_name = jo_act.__class__.__name__

        context = f"{name} | Activation | {act_name}"

        print(f"\n===== Activation: {act_name} =====")

        jo_acts = [jo_act] + default_activations[1:]

        jomlp_model = MLP(layers, jo_acts, default_loss)
        jomlp_model.weight_init()

        torch_model = create_torch_mlp(jomlp_model)

        jomlp_optim = SGD(alpha=0.01)
        torch_optim = optim.SGD(
            torch_model.parameters(), lr=0.01
        )

        compare(
            jomlp_model,
            torch_model,
            x, y,
            jomlp_optim,
            torch_optim,
            get_criterion(default_loss),
            context
        )

    # ----------------------------------------------
    # 2. Loss Tests
    # ----------------------------------------------

    for jo_loss, torch_loss in losses:

        loss_name = jo_loss.__class__.__name__

        if (
            allowed_losses is not None
            and loss_name not in allowed_losses
        ):
            continue

        context = f"{name} | Loss | {loss_name}"

        print(f"\n===== Loss: {loss_name} =====")

        jomlp_model = MLP(
            layers, default_activations, jo_loss
        )
        jomlp_model.weight_init()

        torch_model = create_torch_mlp(jomlp_model)

        jomlp_optim = SGD(alpha=0.01)
        torch_optim = optim.SGD(
            torch_model.parameters(), lr=0.01
        )

        compare(
            jomlp_model,
            torch_model,
            x, y,
            jomlp_optim,
            torch_optim,
            torch_loss,
            context
        )

    # ----------------------------------------------
    # 3. Optimizer Tests
    # ----------------------------------------------

    for jomlp_optim, torch_optim_fn in optimizers:

        optim_name = jomlp_optim.__class__.__name__

        context = f"{name} | Optimizer | {optim_name}"

        print(f"\n===== Optimizer: {optim_name} =====")

        jomlp_model = MLP(
            layers, default_activations, default_loss
        )
        jomlp_model.weight_init()

        torch_model = create_torch_mlp(jomlp_model)

        torch_optim = torch_optim_fn(
            torch_model.parameters()
        )

        compare(
            jomlp_model,
            torch_model,
            x, y,
            jomlp_optim,
            torch_optim,
            get_criterion(default_loss),
            context
        )


# ==================================================
# Result Summary
# ==================================================

def summarize_results(results):

    total = len(results)
    passed = sum(
        result["status"] == "PASS"
        for result in results
    )
    failed = total - passed

    pass_rate = passed / total * 100 if total else 0.0

    print("\n" + "=" * 50)
    print(" TEST SUMMARY")
    print("=" * 50)

    print(f"Total : {total}")
    print(f"PASS  : {passed}")
    print(f"FAIL  : {failed}")
    print(f"Rate  : {pass_rate:.2f}%")

    if failed:
        print("\n" + "-" * 50)
        print(" FAILED CHECKS")
        print("-" * 50)

        for result in results:
            if result["status"] != "FAIL":
                continue

            error = result["max_abs_error"]

            error_text = (
                f"{error:.6e}"
                if error is not None
                else "N/A"
            )

            print(
                f"[FAIL] {result['context']} | "
                f"{result['name']} | "
                f"Error: {error_text}"
            )

            if result["reason"]:
                print(f"       {result['reason']}")

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": pass_rate
    }


# ==================================================
# Result Saving
# ==================================================

def save_results(results, summary):

    result_dir = Path(__file__).resolve().parent / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = result_dir / f"comparison_{timestamp}.csv"
    txt_path = result_dir / f"comparison_{timestamp}.txt"

    # CSV
    pd.DataFrame(results).to_csv(
        csv_path,
        index=False
    )

    # TXT
    with open(txt_path, "w", encoding="utf-8") as file:

        file.write("=" * 50 + "\n")
        file.write("TEST SUMMARY\n")
        file.write("=" * 50 + "\n")

        file.write(f"Total : {summary['total']}\n")
        file.write(f"PASS  : {summary['passed']}\n")
        file.write(f"FAIL  : {summary['failed']}\n")
        file.write(f"Rate  : {summary['pass_rate']:.2f}%\n")

        file.write("\n" + "=" * 50 + "\n")
        file.write("CHECK RESULTS\n")
        file.write("=" * 50 + "\n")

        for result in results:

            error = result["max_abs_error"]

            error_text = (
                f"{error:.6e}"
                if error is not None
                else "N/A"
            )

            file.write(
                f"[{result['status']}] "
                f"{result['context']} | "
                f"{result['name']} | "
                f"Error: {error_text}\n"
            )

            if result["reason"]:
                file.write(
                    f"       {result['reason']}\n"
                )

    print("\n" + "=" * 50)
    print(" RESULTS SAVED")
    print("=" * 50)

    print(f"CSV: {csv_path}")
    print(f"TXT: {txt_path}")


# ==================================================
# Main
# ==================================================

def main():

    global CHECK_RESULTS

    CHECK_RESULTS = []

    data_dir = Path(__file__).resolve().parent.parent / "data"

    # ----------------------------------------------
    # XOR
    # ----------------------------------------------

    xor = pd.read_csv(data_dir / "xor.csv")

    x_xor = xor.drop(
        columns=["Id", "y"]
    ).to_numpy(dtype=np.float64)

    y_xor = xor["y"].to_numpy(
        dtype=np.float64
    ).reshape(-1, 1)

    # ----------------------------------------------
    # IRIS
    # ----------------------------------------------

    iris = pd.read_csv(data_dir / "Iris.csv")

    x_iris = iris.drop(
        columns=["Id", "Species"]
    ).to_numpy(dtype=np.float64)

    classes, indices = np.unique(
        iris["Species"], return_inverse=True
    )

    y_iris = np.eye(
        len(classes), dtype=np.float64
    )[indices]

    # ----------------------------------------------
    # CALIFORNIA HOUSING
    # ----------------------------------------------

    california = pd.read_csv(
        data_dir / "fetch_california_housing.csv"
    )

    x_california = california.drop(
        columns=["MedHouseVal"]
    ).to_numpy(dtype=np.float64)

    y_california = california["MedHouseVal"].to_numpy(
        dtype=np.float64
    ).reshape(-1, 1)

    # ----------------------------------------------
    # ENERGY EFFICIENCY
    # ----------------------------------------------

    enb2012 = pd.read_csv(
        data_dir / "ENB2012_data.csv"
    )

    x_enb2012 = enb2012[
        [f"X{i}" for i in range(1, 9)]
    ].to_numpy(dtype=np.float64).reshape(-1, 8)

    y_enb2012 = enb2012[
        ["Y1", "Y2"]
    ].to_numpy(dtype=np.float64).reshape(-1, 2)

    # ----------------------------------------------
    # Run Tests
    # ----------------------------------------------

    test_dataset(
        "XOR",
        x_xor, y_xor,
        [2, 4, 1],
        [Tanh(), Sigmoid()],
        BCE(),
        allowed_losses=["MSE", "BCE"]
    )

    test_dataset(
        "IRIS",
        x_iris, y_iris,
        [4, 8, 3],
        [ReLU(), Softmax()],
        CCE(),
        allowed_losses=["MSE", "CCE"]
    )

    test_dataset(
        "CALIFORNIA HOUSING",
        x_california, y_california,
        [8, 8, 8, 1],
        [ReLU(), ReLU(), Identity()],
        MSE(),
        allowed_losses=["MSE"]
    )

    test_dataset(
        "ENERGY EFFICIENCY",
        x_enb2012, y_enb2012,
        [8, 16, 16, 2],
        [ReLU(), ReLU(), Identity()],
        MSE(),
        allowed_losses=["MSE"]
    )

    # ----------------------------------------------
    # Summary & Save
    # ----------------------------------------------

    summary = summarize_results(CHECK_RESULTS)

    save_results(CHECK_RESULTS, summary)


if __name__ == "__main__":
    main()
