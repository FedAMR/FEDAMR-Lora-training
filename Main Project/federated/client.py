import torch
import torch.nn as nn
import torch.optim as optim

from federated.model import AMRNet


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def train_client(
    X,
    y,
    global_parameters,
    epochs=2
):

    model = AMRNet(
        input_size=X.shape[1]
    ).to(DEVICE)

    # Load global model
    state_dict = model.state_dict()

    for key, value in zip(
        state_dict.keys(),
        global_parameters
    ):

        state_dict[key] = torch.tensor(
            value,
            dtype=torch.float32
        )

    model.load_state_dict(
        state_dict
    )

    model.train()

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(DEVICE)

    y_tensor = torch.tensor(
        y,
        dtype=torch.long
    ).to(DEVICE)

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):

        optimizer.zero_grad()

        output = model(
            X_tensor
        )

        loss = criterion(
            output,
            y_tensor
        )

        loss.backward()

        optimizer.step()

    # Extract updated parameters
    updated_parameters = [
        value.detach()
        .cpu()
        .numpy()
        .copy()

        for value in
        model.state_dict().values()
    ]

    return (
        updated_parameters,
        len(X),
        loss.item()
    )