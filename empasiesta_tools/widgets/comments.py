import ipywidgets as ipw
from aiida import orm
from IPython.display import clear_output


class CommentsWidget(ipw.VBox):
    def __init__(self, workchain=None):
        if not workchain:
            return
        self.node_uuid = orm.load_node(workchain).uuid

        self.old_comments = ipw.Output()
        btn_add_comment = ipw.Button(description="Add comment")
        self.new_comment = ipw.Textarea(
            value="", disabled=False, layout={"width": "60%"}
        )
        app = ipw.VBox(children=[self.old_comments, self.new_comment, btn_add_comment])

        with self.old_comments:
            clear_output()
            for comment in orm.load_node(self.node_uuid).base.comments.all():
                print(comment.ctime.strftime("%Y-%m-%d %H:%M"))
                print(comment.content)

        btn_add_comment.on_click(self.on_add_click)

        # self.search()
        super().__init__([app])

    def on_add_click(self, _=None):
        node = orm.load_node(self.node_uuid)
        node.base.comments.add(self.new_comment.value)
        self.new_comment.value = ""
        with self.old_comments:
            clear_output()
            for comment in node.base.comments.all():
                print(comment.ctime.strftime("%Y-%m-%d %H:%M"), comment.content)
