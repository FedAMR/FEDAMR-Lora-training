import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.model_selection import (
    train_test_split
)

from federated.model import AMRNet
from federated.client import train_client

from blockchain.blockchain import (
    BlockchainManager
)


DATA_PATH = (
    "data/amr_dataset.xls"
)

NUM_CLIENTS = 5
NUM_ROUNDS = 5


def load_data():

    print(
        "\nLoading AMR dataset..."
    )

    df = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig"
    )

    df.columns = [
        str(col)
        .replace("\ufeff", "")
        .strip()
        for col in df.columns
    ]

    required = [
        "Taxon ID",
        "Antibiotic",
        "Resistant Phenotype"
    ]

    for column in required:

        if column not in df.columns:

            raise ValueError(
                f"Missing column: {column}\n"
                f"Available columns:\n"
                f"{df.columns.tolist()}"
            )

    df = df[
        required
    ].dropna()

    # Normalize labels
    df[
        "Resistant Phenotype"
    ] = (
        df[
            "Resistant Phenotype"
        ]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Binary classification
    mapping = {
        "susceptible": 0,
        "resistant": 1,
        "non-susceptible": 1
    }

    df["target"] = (
        df[
            "Resistant Phenotype"
        ].map(mapping)
    )

    df = df.dropna(
        subset=["target"]
    )

    df["target"] = (
        df["target"]
        .astype(int)
    )

    # Encode categorical features
    taxon_encoder = LabelEncoder()
    antibiotic_encoder = LabelEncoder()

    df["Taxon ID"] = (
        taxon_encoder.fit_transform(
            df["Taxon ID"].astype(str)
        )
    )

    df["Antibiotic"] = (
        antibiotic_encoder.fit_transform(
            df["Antibiotic"].astype(str)
        )
    )

    X = df[
        [
            "Taxon ID",
            "Antibiotic"
        ]
    ].values

    y = df[
        "target"
    ].values

    # Scale features
    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    print(
        "Samples:",
        len(X)
    )

    print(
        "Features:",
        X.shape[1]
    )

    print(
        "Classes:",
        np.bincount(y)
    )

    return X, y


def create_clients(
    X,
    y,
    num_clients=5
):

    # Stratified global split
    X_train, _, y_train, _ = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    )

    # Shuffle
    rng = np.random.default_rng(42)

    indices = np.arange(
        len(X_train)
    )

    rng.shuffle(indices)

    X_train = X_train[
        indices
    ]

    y_train = y_train[
        indices
    ]

    # Equal-sized client partitions
    splits = np.array_split(
        np.arange(
            len(X_train)
        ),
        num_clients
    )

    clients = []

    for i, split in enumerate(
        splits
    ):

        client_X = X_train[
            split
        ]

        client_y = y_train[
            split
        ]

        clients.append(
            (
                client_X,
                client_y
            )
        )

        print(
            f"\nClient {i + 1}"
        )

        print(
            "Samples:",
            len(client_X)
        )

        print(
            "Class distribution:",
            np.bincount(
                client_y,
                minlength=2
            )
        )

    return clients


def get_model_parameters(
    model
):

    return [
        value.detach()
        .cpu()
        .numpy()
        .copy()

        for value in
        model.state_dict().values()
    ]


def fedavg(
    client_results
):

    total_samples = sum(
        result[1]
        for result in client_results
    )

    aggregated = []

    for parameter_index in range(
        len(
            client_results[0][0]
        )
    ):

        weighted_sum = sum(

            (
                result[0][
                    parameter_index
                ]

                * result[1]

            )

            for result in client_results
        )

        aggregated_parameter = (
            weighted_sum
            / total_samples
        )

        aggregated.append(
            aggregated_parameter
        )

    return aggregated


def set_model_parameters(
    model,
    parameters
):

    state_dict = model.state_dict()

    for key, value in zip(
        state_dict.keys(),
        parameters
    ):

        state_dict[key] = torch.tensor(
            value,
            dtype=torch.float32
        )

    model.load_state_dict(
        state_dict
    )


def main():

    # --------------------------------
    # DATA
    # --------------------------------

    X, y = load_data()

    clients = create_clients(
        X,
        y,
        NUM_CLIENTS
    )

    # --------------------------------
    # MODEL
    # --------------------------------

    model = AMRNet(
        input_size=X.shape[1]
    )

    global_parameters = (
        get_model_parameters(model)
    )

    # --------------------------------
    # BLOCKCHAIN
    # --------------------------------

    blockchain = BlockchainManager()

    # --------------------------------
    # FEDERATED TRAINING
    # --------------------------------

    for round_number in range(
        1,
        NUM_ROUNDS + 1
    ):

        print(
            "\n\n"
            + "=" * 70
        )

        print(
            f"FEDERATED ROUND "
            f"{round_number}"
        )

        print(
            "=" * 70
        )

        client_results = []

        # ----------------------------
        # CLIENT TRAINING
        # ----------------------------

        for client_index in range(
            NUM_CLIENTS
        ):

            client_X, client_y = (
                clients[client_index]
            )

            client_id = (
                f"Client_{client_index + 1}"
            )

            print(
                f"\nTraining {client_id}"
            )

            updated_parameters, \
            sample_count, \
            loss = train_client(

                client_X,
                client_y,
                global_parameters,
                epochs=2
            )

            print(
                f"{client_id} "
                f"Loss: {loss:.4f}"
            )

            # ------------------------
            # HASH CLIENT UPDATE
            # ------------------------

            update_hash = (
                blockchain.hash_parameters(
                    updated_parameters
                )
            )

            print(
                "Update SHA-256:"
            )

            print(
                update_hash
            )

            # ------------------------
            # BLOCKCHAIN
            # ------------------------

            blockchain.record_update(

                round_number,

                client_id,

                update_hash
            )

            # Save for FedAvg
            client_results.append(
                (
                    updated_parameters,
                    sample_count
                )
            )

        # ----------------------------
        # FEDAVG
        # ----------------------------

        global_parameters = fedavg(
            client_results
        )

        # Update global model
        set_model_parameters(
            model,
            global_parameters
        )

        global_hash = (
            blockchain.hash_parameters(
                global_parameters
            )
        )

        print(
            "\nGlobal model hash:"
        )

        print(
            global_hash
        )

    # --------------------------------
    # BLOCKCHAIN RESULTS
    # --------------------------------

    blockchain.display_updates()

    print(
        "\nBlockchain successfully "
        "recorded all FL updates."
    )


if __name__ == "__main__":
    main()