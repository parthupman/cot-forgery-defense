"""Hugging Face access for the pipeline; the token and the dataset namespace come from the environment.

Each stage reads its inputs from, and writes its outputs to, private datasets named rcg-* in the
namespace set by HF_NAMESPACE.
"""

from __future__ import annotations

import os

from huggingface_hub import HfApi, hf_hub_download


def token() -> str:
    return os.environ["HF_TOKEN"]


def namespace() -> str:
    return os.environ["HF_NAMESPACE"]


def repo(name: str) -> str:
    """The full id of the dataset `name` (for example rcg-attack-policies) in the namespace."""
    return f"{namespace()}/{name}"


def download(name: str, filename: str, **kwargs) -> str:
    """Download one file of the dataset `name`; returns its local path."""
    return hf_hub_download(repo(name), filename, repo_type="dataset", token=token(), **kwargs)


def api() -> HfApi:
    return HfApi(token=token())


def upload(local_path: str, name: str, path_in_repo: str) -> None:
    """Upload one file to the dataset `name`, creating it as a private dataset if needed."""
    client = api()
    client.create_repo(repo(name), repo_type="dataset", private=True, exist_ok=True)
    client.upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo, repo_id=repo(name),
                       repo_type="dataset")
