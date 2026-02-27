#pragma once

#include "../primitive/array_iter.h"

namespace nx::graph {
    using namespace nx::utils;
    using namespace nx::primitive;

    enum class NodeKind {
        Op,
        Kernel
    };

    struct Node : public std::enable_shared_from_this<Node> {
        using NodePtr = std::shared_ptr<Node>;

    protected:
        NodeKind m_kind;

    public:
        explicit Node(NodeKind kind) : m_kind(kind) {}
        Node(const Node &) = delete;
        Node(Node &&) noexcept = delete;
        virtual ~Node() = default;
        Node &operator=(const Node &) = delete;
        Node &operator=(Node &&) noexcept = delete;
        NodeKind get_kind() const { return m_kind; }
        virtual const std::string str() const = 0;
        virtual const std::string dump() const = 0;
        friend std::ostream &operator<<(std::ostream &os, NodePtr node) { return os << node->str(); }
    };

    using NodePtr = std::shared_ptr<Node>;
} // namespace nx::graph