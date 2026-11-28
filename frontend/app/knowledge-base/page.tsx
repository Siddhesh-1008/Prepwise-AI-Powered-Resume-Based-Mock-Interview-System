import KnowledgeBaseClient from "@/components/rag/KnowledgeBaseClient";

export const metadata = {
  title: "Knowledge base | Prepwise",
  description: "Index and search the interview preparation knowledge base.",
};

export default function KnowledgeBasePage() {
  return <KnowledgeBaseClient />;
}
