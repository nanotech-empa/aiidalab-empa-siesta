"""Read result metadata and files without retaining AiiDA ORM objects."""

from contextlib import contextmanager

from aiida import orm


def result_summary(identifier):
    node = orm.load_node(identifier)
    outputs = list(node.outputs)
    return {
        "uuid": node.uuid,
        "pk": node.pk,
        "description": node.description,
        "initial_structure_uuid": node.inputs.structure.uuid,
        "optimized_structure_uuid": node.outputs.output_structure.uuid
        if "output_structure" in outputs
        else None,
        "parameters": node.outputs.output_parameters.get_dict()
        if "output_parameters" in outputs
        else {},
        "outputs": outputs,
        "exit_status": node.exit_status,
    }


def _retrieved(identifier):
    node = orm.load_node(identifier)
    if "retrieved" in node.outputs:
        return node.outputs.retrieved
    children = sorted(
        (
            child
            for child in node.called_descendants
            if isinstance(child, orm.CalcJobNode) and "retrieved" in child.outputs
        ),
        key=lambda child: child.ctime,
    )
    if not children:
        raise ValueError("This process has no retrieved calculation files yet.")
    return children[-1].outputs.retrieved


class RetrievedFiles:
    """A UUID-only adapter whose repository handles live for one read operation."""

    def __init__(self, identifier):
        self.uuid = str(identifier)

    def list_object_names(self):
        return _retrieved(self.uuid).base.repository.list_object_names()

    def get_object_content(self, name, mode="r"):
        with self.open(name, mode=mode) as stream:
            return stream.read()

    @contextmanager
    def open(self, name, mode="r"):
        retrieved = _retrieved(self.uuid)
        with retrieved.base.repository.open(name, mode=mode) as stream:
            yield stream
