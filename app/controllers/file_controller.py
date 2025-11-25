class FileController:
    def __init__(self):
        self._service = None

    @property
    def service(self):
        if self._service is None:
            from app.services.file_service import FileService
            self._service = FileService()
        return self._service

    async def get_file_info(self, file):
        return await self.service.extract_file_info(file)

    async def index_file(self, file):
        return await self.service.index_file(file)

    async def similarity_search(self, query, namespace):
        return await self.service.search_similarity(query, namespace)
